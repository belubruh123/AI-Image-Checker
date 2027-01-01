"""Human-made art, graphics and screenshots for the real class.

Without them "drawing" or "graphic" becomes a cue for AI, because most non-photographic images in
AI datasets are generated. Split by file hash into train, val and a locked `human` test.

    python extra_real.py --out ../data/extra
"""
import argparse
import hashlib
import random
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pyarrow.parquet as pq

from hfparquet import HUB, RangeFile, get, list_files
from openfake_pull import COMPACT, encode, group_images

# name: (repository, folder, image column, images wanted, most row groups to read)
PARQUET = {
    "painting": ("huggan/wikiart", "data", "image", 900, 3),
    "card_art": ("TrevorJS/mtg-scryfall-cropped-art", "data", "image", 900, 12),
    "app_screen": ("bevaya/RICO-Screen2Words", "data", "image", 600, 8),
    "infographic": ("ayoubkirouane/infographic-VQA", "data", "images", 450, 5),
    "cartoon": ("Norod78/cartoon-blip-captions", "data", "image", 600, 1),
}
STEAM = ("taesiri/steam_screenshots_samples_1", "game_screen", 600)


def save(data, name, out, compact):
    """Same storage as openfake_pull.py: native pixels, centre crop, JPEG 97 without subsampling."""
    img = cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR)
    if img is None:
        return 0
    digest = hashlib.sha256(data).hexdigest()
    bucket = int(digest[:8], 16) % 100
    split = "human" if bucket < 15 else "val" if bucket < 25 else "train"
    dst = out / split / "real" / name / f"{digest[:20]}.jpg"
    dst.parent.mkdir(parents=True, exist_ok=True)
    dst.write_bytes(encode(img, *(COMPACT if compact and split == "train" else ())))
    return 1


def read_group(repo, path, size, group, column, rows):
    f = pq.ParquetFile(RangeFile(repo, path, size))
    g = f.metadata.row_group(group)
    chunk = next(g.column(i) for i in range(g.num_columns) if g.column(i).path_in_schema.endswith("bytes"))
    rows = [r for r in rows if r < g.num_rows]
    if column == "image" and chunk.compression == "UNCOMPRESSED" and not chunk.has_dictionary_page:
        return [data for _, data in group_images(RangeFile(repo, path, size), chunk, rows)]
    col = f.read_row_group(group, columns=[column])[column]
    first = (col[r].as_py() for r in rows)
    return [(v[0] if isinstance(v, list) else v)["bytes"] for v in first if v]


def parquet_source(name, out, times, compact):
    repo, folder, column, want, most = PARQUET[name]
    want, most = want * times, most * times
    rng, files = random.Random(name), list_files(repo, folder)
    rng.shuffle(files)
    picked = []
    for path, size in files:
        md = pq.ParquetFile(RangeFile(repo, path, size)).metadata
        groups = [(path, size, g, md.row_group(g).num_rows) for g in range(md.num_row_groups)]
        picked += rng.sample(groups, min(len(groups), max(1, most // min(len(files), 3))))
        if len(picked) >= most:
            break
    share = -(-want // len(picked))
    n = 0
    for path, size, g, rows in picked:
        for data in read_group(repo, path, size, g, column, rng.sample(range(rows), min(rows, share))):
            n += save(data, name, out, compact)
    return name, n


def file_source(out, times, compact):
    repo, name, want = STEAM
    tree = get(f"{HUB}/api/datasets/{repo}/tree/main?recursive=true&limit=1000").json()
    files = [f["path"] for f in tree if f["path"].lower().endswith((".jpg", ".jpeg", ".png"))]
    files = random.Random(0).sample(files, min(want * times, len(files)))
    with ThreadPoolExecutor(8) as pool:
        data = pool.map(lambda p: get(f"{HUB}/datasets/{repo}/resolve/main/{p}").content, files)
        return name, sum(save(d, name, out, compact) for d in data)


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--times", type=int, default=1, help="how many times the standard number of images")
    ap.add_argument("--compact", action="store_true", help="store training images smaller")
    args = ap.parse_args()
    out, start = Path(args.out), time.time()
    with ThreadPoolExecutor(6) as pool:
        jobs = {name: pool.submit(parquet_source, name, out, args.times, args.compact) for name in PARQUET}
        jobs["game_screen"] = pool.submit(file_source, out, args.times, args.compact)
        for name, job in jobs.items():
            try:
                print(f"{name}: {job.result()[1]} images ({time.time() - start:.0f}s)", flush=True)
            except Exception as e:
                print(f"{name}: FAILED {type(e).__name__} {e}", flush=True)


if __name__ == "__main__":
    main()
