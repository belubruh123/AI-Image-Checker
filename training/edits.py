"""Real photos changed by AI, for the AI class.

    python edits.py --out ../data/edits [--times 4]

nano_banana_edit   Pico-Banana-400K: Open Images photos edited by Nano Banana, which redraws every pixel
patch_MODEL        OpenSDI: photos where a model filled in a masked part. Only the filled part is stored,
                   because the rest may still be the original photo. FLUX patches are kept for the
                   locked `edit` test, so that it measures a model never seen editing in training.
"""
import argparse
import random
import time
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path

import cv2
import numpy as np
import pyarrow.parquet as pq

from extra_real import by_key, download, store
from hfparquet import RangeFile, get, list_files

PICO = "https://ml-site.cdn-apple.com/datasets/pico-banana-300k/nb/"
PATCH = 256  # shortest side of a stored patch


def nano_banana_edit(n, rng):
    lines = get(PICO + "manifest/sft_manifest.txt").text.split()
    names = [x for x in lines if x.lower().endswith((".png", ".jpg", ".jpeg", ".webp"))]
    print(f"nano_banana_edit: {len(names)} listed, such as {names[:1]}", flush=True)
    jobs = [(x if x.startswith("http") else PICO + x.lstrip("/"), x) for x in rng.sample(names, min(len(names), 2000 * n))]
    for data, key in download(jobs):
        yield cv2.imdecode(np.frombuffer(data, np.uint8), cv2.IMREAD_COLOR), by_key(key, n, val=5, human=10), "nano_banana_edit"


def filled_part(img, mask):
    """The largest square, of at least PATCH pixels, that is nearly all inside the mask."""
    mask = (cv2.resize(mask, img.shape[1::-1], interpolation=cv2.INTER_NEAREST) > 127).astype(np.float64)
    total = cv2.integral(mask)
    for side in range(min(mask.shape) // 32 * 32, PATCH - 1, -32):
        inside = total[side:, side:] - total[:-side, side:] - total[side:, :-side] + total[:-side, :-side]
        y, x = np.unravel_index(inside.argmax(), inside.shape)
        if inside[y, x] >= 0.97 * side * side:
            return img[y:y + side, x:x + side]
    return None


def patches(n, rng):
    files = [("nebula/OpenSDI_test", *f) for f in list_files("nebula/OpenSDI_test", "data")]
    files += [("nebula/OpenSDI_train", *f) for f in list_files("nebula/OpenSDI_train", "data")]
    by = {}
    for repo, path, size in files:
        by.setdefault(Path(path).name.split("-")[0], []).append((repo, path, size))

    def read(job):
        repo, path, size, group = job
        f = pq.ParquetFile(RangeFile(repo, path, size))
        keys = f.read_row_group(group, columns=["key"])["key"].to_pylist()
        if not any(k.startswith("partial/") and "/fake/" in k for k in keys):
            return []
        out = []
        for r in f.read_row_group(group, columns=["key", "image", "mask"]).to_pylist():
            if r["key"].startswith("partial/") and "/fake/" in r["key"] and r["mask"] and r["mask"]["bytes"]:
                img = cv2.imdecode(np.frombuffer(r["image"]["bytes"], np.uint8), cv2.IMREAD_COLOR)
                mask = cv2.imdecode(np.frombuffer(r["mask"]["bytes"], np.uint8), cv2.IMREAD_GRAYSCALE)
                part = filled_part(img, mask) if img is not None and mask is not None else None
                if part is not None:
                    out.append((part, Path(r["key"]).name))
        return out
    for model, paths in sorted(by.items()):
        groups = []
        for repo, path, size in rng.sample(paths, min(len(paths), 6 * n)):
            total = pq.ParquetFile(RangeFile(repo, path, size)).metadata.num_row_groups
            groups += [(repo, path, size, g) for g in rng.sample(range(total), min(total, 6))]
        with ThreadPoolExecutor(6) as pool:
            for found in pool.map(read, groups):
                for part, key in found:
                    yield part, "edit" if model == "flux" else by_key(key, 1, val=8, human=0), f"patch_{model}"


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", type=Path, required=True)
    ap.add_argument("--times", type=int, default=1)
    args = ap.parse_args()
    for source in (nano_banana_edit, patches):
        n, start = {}, time.time()
        try:
            for img, split, name in source(args.times, random.Random(source.__name__)):
                split = "edit" if split == "human" else split
                if img is not None:
                    store(img, split, "ai", name, args.out, compact=split == "train")
                    n[name, split] = n.get((name, split), 0) + 1
        except Exception as e:
            print(f"{source.__name__}: stopped by {type(e).__name__}: {str(e)[:200]}", flush=True)
        print(f"{source.__name__}: {n} in {time.time() - start:.0f}s", flush=True)


if __name__ == "__main__":
    main()
