"""Build a clean manifest from raw image folders.

Drops corrupt, tiny and blank files, removes exact and near duplicates (also across
classes), and assigns splits per duplicate group so nothing leaks from train to test.

    python clean.py --source coco:real:DIR[:train] --tree train=DIR --tree test=DIR --out manifest.parquet

    python clean.py --tree train=DIR --pack data0.bin        check pictures and pack them into one file
    python clean.py --merge data0.parquet data1.parquet --out manifest.parquet

A tree holds {real,ai}/SOURCE/ folders that all belong to the given split. When a picture also
appears in a locked split, the training copy is the one dropped.
"""
import argparse
import hashlib
import io
from collections import Counter
from multiprocessing import Pool
from pathlib import Path

import cv2
import numpy as np
import pyarrow as pa
import pyarrow.parquet as pq
from PIL import Image, ImageOps

cv2.setNumThreads(0)
Image.MAX_IMAGE_PIXELS = 80_000_000
EXTS = {".jpg", ".jpeg", ".png", ".webp", ".bmp"}
MIN_SHORT = 256
BLANK_STD = 6.0
THUMB_DIFF = 6.0
LOCKED = ("test", "reddit", "human", "edit", "dev_ood")
POPCOUNT = np.array([bin(i).count("1") for i in range(256)], np.uint8)


def phash(gray):
    """64-bit DCT hash: survives resizing and recompression."""
    d = cv2.dct(cv2.resize(gray, (32, 32), interpolation=cv2.INTER_AREA).astype(np.float32))
    low = d[:8, :8].flatten()
    return np.packbits(low > np.median(low[1:])).tobytes()


def probe(job):
    path, source, label, split = job
    rec = dict(path=str(path), source=source, label=label, split=split, reason="", w=0, h=0, fmt="",
               bytes=0, qmean=0.0, sha="", phash=b"", thumb=b"")
    try:
        raw = Path(path).read_bytes()
        im = Image.open(io.BytesIO(raw))
        rec["fmt"] = im.format or ""
        q = getattr(im, "quantization", None)
        if q:
            rec["qmean"] = float(np.mean(q[min(q)]))
        im = ImageOps.exif_transpose(im).convert("RGB")  # full decode, so truncation raises
    except Exception as e:
        rec["reason"] = f"corrupt:{type(e).__name__}"
        return rec
    a = np.asarray(im)
    rec.update(w=im.width, h=im.height, bytes=len(raw), sha=hashlib.sha256(raw).hexdigest())
    if min(im.size) < MIN_SHORT:
        rec["reason"] = "too_small"
        return rec
    gray = cv2.cvtColor(a, cv2.COLOR_RGB2GRAY)
    if gray.std() < BLANK_STD:
        rec["reason"] = "blank"
        return rec
    rec["phash"] = phash(gray)
    rec["thumb"] = cv2.resize(a, (16, 16), interpolation=cv2.INTER_AREA).tobytes()
    return rec


def group_duplicates(recs):
    """Union near duplicates. Four 16-bit bands find every pair within Hamming distance 3."""
    parent = list(range(len(recs)))

    def find(i):
        while parent[i] != i:
            parent[i] = parent[parent[i]]
            i = parent[i]
        return i

    hashes = np.array([np.frombuffer(r["phash"], np.uint8) for r in recs]).reshape(-1, 8)
    thumbs = np.array([np.frombuffer(r["thumb"], np.uint8) for r in recs]).reshape(len(recs), -1)
    for band in range(4):
        buckets = {}
        for i, h in enumerate(hashes):
            buckets.setdefault(h[2 * band:2 * band + 2].tobytes(), []).append(i)
        for ids in buckets.values():
            ids = np.array(ids)
            for n, i in enumerate(ids[:-1]):
                rest = ids[n + 1:]
                near = POPCOUNT[hashes[rest] ^ hashes[i]].sum(1) <= 3
                for j in rest[near]:
                    diff = np.abs(thumbs[i].astype(np.int16) - thumbs[j].astype(np.int16)).mean()
                    if diff < THUMB_DIFF:
                        parent[find(int(j))] = find(int(i))
    return [find(i) for i in range(len(recs))]


def clean(jobs, workers=4):
    with Pool(workers) as pool:
        return settle(pool.map(probe, jobs, chunksize=32))


def pack(recs, out):
    """Write the usable pictures into one file, and next to it a table with their hashes for --merge."""
    with open(out, "wb") as f:
        for r in recs:
            if not r["reason"]:
                at = f.tell()
                f.write(Path(r["path"]).read_bytes())
                r["path"] = f"{out.name}:{at}:{f.tell() - at}"
    pq.write_table(pa.Table.from_pylist(recs), out.with_suffix(".parquet"))


def settle(recs):
    """Resolve duplicates and assign splits."""
    good = [r for r in recs if not r["reason"]]
    groups = {}
    for r, g in zip(good, group_duplicates(good) if good else []):
        groups.setdefault(g, []).append(r)
    for members in groups.values():
        if len({m["label"] for m in members}) > 1:  # same picture under both labels: trust neither
            for m in members:
                m["reason"] = "label_conflict"
            continue
        members.sort(key=lambda m: (m["split"] not in LOCKED, -m["w"] * m["h"], m["path"]))
        for m in members[1:]:
            m["reason"] = "duplicate"
    for r in recs:
        bucket = int(r["sha"][:8], 16) % 100 if r["sha"] else 0
        r["split"] = r["split"] or ("test" if bucket < 10 else "val" if bucket < 20 else "train")
    return recs


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--source", action="append", default=[], help="name:real|ai:directory[:split]")
    ap.add_argument("--tree", action="append", default=[], help="split=directory with real/ and ai/")
    ap.add_argument("--out")
    ap.add_argument("--pack", type=Path, help="pack the pictures into this file, without looking for duplicates yet")
    ap.add_argument("--merge", nargs="+", default=[], help="tables written by --pack")
    ap.add_argument("--drop", nargs="+", default=[], help="sources to leave out")
    ap.add_argument("--workers", type=int, default=4)
    args = ap.parse_args()
    jobs = []
    for spec in args.source:
        name, label, folder, *split = spec.split(":")
        if label not in ("real", "ai"):
            ap.error(f"label must be real or ai: {spec}")
        files = sorted(p for p in Path(folder).rglob("*") if p.suffix.lower() in EXTS)
        jobs += [(str(p), name, int(label == "ai"), "".join(split)) for p in files]
    for spec in args.tree:
        split, folder = spec.split("=", 1)
        for label in ("real", "ai"):
            files = sorted(p for p in (Path(folder) / label).rglob("*") if p.suffix.lower() in EXTS)
            jobs += [(str(p), p.parent.name, int(label == "ai"), split) for p in files]
    if args.merge:
        recs = settle([r for p in args.merge for r in pq.read_table(p).to_pylist()])
    elif not jobs:
        ap.error("no images found")
    elif args.pack:
        with Pool(args.workers) as pool:
            recs = pool.map(probe, jobs, chunksize=32)
        pack(recs, args.pack)
        print(f"packed {sum(not r['reason'] for r in recs)} of {len(recs)}, {args.pack.stat().st_size / 1e9:.1f} GB")
        return
    else:
        recs = clean(jobs, args.workers)
    kept = [{k: v for k, v in r.items() if k not in ("phash", "thumb", "reason")}
            for r in recs if not r["reason"] and r["source"] not in args.drop]
    pq.write_table(pa.Table.from_pylist(kept), args.out)
    print(f"scanned {len(recs)}, kept {len(kept)}")
    print("dropped:", dict(Counter(r["reason"] for r in recs if r["reason"])))
    print("splits:", dict(Counter((r["split"], r["label"]) for r in kept)))
    print("formats:", dict(Counter((r["label"], r["fmt"]) for r in kept)))


if __name__ == "__main__":
    main()
