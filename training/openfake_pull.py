"""Download a balanced selection of OpenFake images, fetching only the pages that hold them.

    python openfake_pull.py --index ../data/openfake_index.parquet --out ../data/openfake [--limit N]
    python openfake_pull.py ... --more 1500 --more-real 30000 --compact --shard 0/3    a larger set, in three parts

Every image, real or AI, is stored the same way: native pixels, at most 1536 px per side
(centre crop, never resampled), JPEG quality 97 without chroma subsampling.
"""
import argparse
import random
import struct
import threading
import time
from collections import Counter, defaultdict
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pyarrow.parquet as pq

from hfparquet import RangeFile

cv2.setNumThreads(1)
REPO = "ComplexDataLab/OpenFake"
CAP = 1536
# Images per source and split. test and reddit are locked: final evaluation only.
QUOTA = {
    "train": ({"laion": 6000, "pexels": 5000}, 220),
    "validation": ({"laion": 450, "pexels": 450}, 15),
    "test": ({"docci": 1400, "imagenet": 1400}, 150),
    "reddit": ({"reddit": 1000}, 1000),
    "t2i": ({}, 200),  # generators released after the core set: unseen-generator development set
}
COMPACT = (1024, 95)  # size cap and JPEG quality of training pictures with --compact, the same for both classes
SKIP = {"tiny-random-sana"}  # randomly initialised model, outputs noise
UNDATED = {"pexels"}  # real photos without a date, which could hide AI pictures


class Thrift:
    """Just enough of the compact protocol to read a parquet page header."""

    def __init__(self, buf):
        self.b, self.i = buf, 0

    def varint(self):
        shift = out = 0
        while True:
            c = self.b[self.i]
            self.i += 1
            out |= (c & 127) << shift
            if c < 128:
                return out
            shift += 7

    def value(self, kind):
        if kind in (1, 2):
            return kind == 1
        if kind == 3:
            self.i += 1
        elif kind in (4, 5, 6):
            v = self.varint()
            return (v >> 1) ^ -(v & 1)
        elif kind == 7:
            self.i += 8
        elif kind == 8:
            n = self.varint()
            self.i += n
            if self.i > len(self.b):
                raise IndexError
        elif kind == 12:
            return self.struct()
        else:
            raise ValueError(f"unexpected thrift type {kind}")

    def struct(self):
        out, field = {}, 0
        while True:
            c = self.b[self.i]
            self.i += 1
            if c == 0:
                return out
            field = field + (c >> 4) if c >> 4 else self.value(5)
            out[field] = self.value(c & 15)


def read_at(f, pos, n):
    f.seek(pos)
    return f.read(n)


def page_header(f, pos, end):
    for n in (512, 65536):
        t = Thrift(read_at(f, pos, min(n, end - pos)))
        try:
            return t.struct(), t.i
        except IndexError:
            continue
    raise OSError("page header too large")


def group_images(f, chunk, wanted):
    """Yield (row, bytes) for the wanted rows of one uncompressed, plainly encoded column chunk."""
    wanted = sorted(wanted)
    pos, end = chunk.data_page_offset, chunk.data_page_offset + chunk.total_compressed_size
    row = 0
    while wanted and pos < end:
        h, used = page_header(f, pos, end)
        size = h[3]
        if h[1] == 0:  # data page v1
            n, skip_levels = h[5][1], True
        elif h[1] == 3:  # data page v2
            n, skip_levels = h[8][1], False
        else:
            pos += used + size
            continue
        if wanted[0] < row + n:
            body, at = read_at(f, pos + used, size), 0
            if skip_levels:
                at = 4 + struct.unpack_from("<I", body)[0]
            else:
                at = h[8][5] + h[8][6]
            for r in range(row, row + n):
                size_r = struct.unpack_from("<I", body, at)[0]
                if r == wanted[0]:
                    yield r, body[at + 4:at + 4 + size_r]
                    wanted.pop(0)
                    if not wanted:
                        break
                at += 4 + size_r
        row += n
        pos += used + size


def encode(img, cap=CAP, quality=97):
    """Centre crop to `cap`, never resampled, and JPEG without chroma subsampling."""
    h, w = img.shape[:2]
    y, x = max(0, (h - cap) // 2), max(0, (w - cap) // 2)
    return cv2.imencode(".jpg", img[y:y + cap, x:x + cap], [
        cv2.IMWRITE_JPEG_QUALITY, quality,
        cv2.IMWRITE_JPEG_SAMPLING_FACTOR, cv2.IMWRITE_JPEG_SAMPLING_FACTOR_444])[1].tobytes()


def choose(index, rng, more=0, more_real=0):
    """Random rows per source up to the quota.

    `more` raises the training quotas without changing any other choice, so the locked tests stay the same.
    """
    extra = random.Random(1)
    by = defaultdict(list)
    for r in index:
        if r["model"] not in SKIP:
            by[r["config"], r["label"], r["model"]].append(r)
    out = []
    for (config, label, model), rows in sorted(by.items()):
        real, fake = QUOTA[config]
        n = real.get(model, 0) if label == "real" else fake
        if config == "t2i":  # stored so that whole row groups must be read: use as few as possible
            groups = sorted({(r["path"], r["group"]) for r in rows})
            rng.shuffle(groups)
            order = {g: i for i, g in enumerate(groups)}
            out += sorted(rows, key=lambda r: (order[r["path"], r["group"]], r["row"]))[:n]
            continue
        picked = rng.sample(rows, min(n, len(rows)))
        out += picked
        wanted = (more_real if label == "real" else more) if config == "train" else 0
        if wanted > len(picked):
            used = {(r["path"], r["group"], r["row"]) for r in picked}
            rest = [r for r in rows if (r["path"], r["group"], r["row"]) not in used]
            out += extra.sample(rest, min(wanted - len(picked), len(rest)))
    return out


def part_of(rows, shard):
    """Part k of n ("k/n") of the training rows, split by row group. The other splits are in part 0."""
    k, n = map(int, shard.split("/"))
    at = {g: i for i, g in enumerate(sorted({(r["path"], r["group"]) for r in rows}))}
    return [r for r in rows if (at[r["path"], r["group"]] % n == k if r["config"] == "train" else k == 0)]


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--index", required=True)
    ap.add_argument("--out", required=True)
    ap.add_argument("--threads", type=int, default=48)
    ap.add_argument("--limit", type=int, help="stop after this many images, for a speed test")
    ap.add_argument("--more", type=int, default=0, help="training images per generator")
    ap.add_argument("--more-real", type=int, default=0, help="training images per real source")
    ap.add_argument("--compact", action="store_true", help="store training images smaller")
    ap.add_argument("--shard", default="0/1", help="fetch only part k of n, written k/n")
    args = ap.parse_args()
    rng, out = random.Random(0), Path(args.out)
    picked = part_of(choose(pq.read_table(args.index).to_pylist(), rng, args.more, args.more_real), args.shard)

    picked = [r for r in picked if r["model"] not in UNDATED]

    def target(r):
        name = f"{Path(r['path']).stem}-{r['group']}-{r['row']}.jpg"
        kind = "ai" if r["label"] == "fake" else "real"
        return out / r["config"] / kind / r["model"].replace("/", "_") / name

    todo = [r for r in picked if not target(r).exists()]
    groups = defaultdict(list)
    for r in todo:
        groups[r["path"], r["size"], r["group"]].append(r)
    jobs = list(groups.items())
    rng.shuffle(jobs)
    if args.limit:
        keep, n = [], 0
        for j in jobs:
            if n >= args.limit:
                break
            keep.append(j)
            n += len(j[1])
        jobs = keep
    print(f"{len(picked)} chosen, {sum(len(v) for _, v in jobs)} to fetch from {len(jobs)} row groups", flush=True)
    stats, lock, start = Counter(), threading.Lock(), time.time()
    metadata, meta_lock = {}, defaultdict(threading.Lock)

    def work(job):
        (path, size, group), rows = job
        try:
            with meta_lock[path]:
                if path not in metadata:
                    metadata[path] = pq.ParquetFile(RangeFile(REPO, path, size)).metadata
            g = metadata[path].row_group(group)
            chunk = next(g.column(i) for i in range(g.num_columns) if g.column(i).path_in_schema == "image.bytes")
            by_row = {r["row"]: r for r in rows}
            f = RangeFile(REPO, path, size)
            if chunk.compression == "UNCOMPRESSED" and not chunk.has_dictionary_page:
                images = group_images(f, chunk, by_row)
            else:  # other layouts: let pyarrow read the whole row group
                col = pq.ParquetFile(f, metadata=metadata[path]).read_row_group(group, columns=["image.bytes"])
                images = [(i, col["image"][i].as_py()["bytes"]) for i in by_row]
            for row, data in images:
                img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
                if img is None:
                    with lock:
                        stats["undecodable"] += 1
                    continue
                buf = encode(img, *(COMPACT if args.compact and by_row[row]["config"] == "train" else ()))
                dst = target(by_row[row])
                dst.parent.mkdir(parents=True, exist_ok=True)
                tmp = dst.with_suffix(".part")
                tmp.write_bytes(buf)
                tmp.rename(dst)
                with lock:
                    stats["saved"] += 1
                    stats["down"] += len(data)
                    stats["disk"] += len(buf)
                    if stats["saved"] % 1000 == 0:
                        s = time.time() - start
                        print(f"{stats['saved']} images, {stats['down'] / 1e6 / s:.0f} MB/s, {s:.0f}s", flush=True)
        except Exception as e:
            with lock:
                stats["failed_groups"] += 1
                if stats["failed_groups"] <= 5:
                    print(f"failed {path} group {group}: {type(e).__name__} {e}", flush=True)

    with ThreadPoolExecutor(args.threads) as pool:
        list(pool.map(work, jobs))
    s = time.time() - start
    print(f"done in {s:.0f}s: {dict(stats)}, {stats['down'] / 1e6 / s:.1f} MB/s, "
          f"{stats['saved'] / s:.1f} img/s, {stats['disk'] / max(1, stats['saved']) / 1e3:.0f} kB each", flush=True)


if __name__ == "__main__":
    main()
