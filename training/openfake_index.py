"""Index which generator each OpenFake row comes from, without downloading any images.

    python openfake_index.py --out ../data/openfake_index.parquet [--train-files 120]
"""
import argparse
import time
from collections import Counter
from concurrent.futures import ThreadPoolExecutor

import pyarrow as pa
import pyarrow.parquet as pq

from hfparquet import RangeFile, list_files

REPO = "ComplexDataLab/OpenFake"


def index_file(job):
    config, path, size = job
    f = pq.ParquetFile(RangeFile(REPO, path, size))
    rows = []
    for g in range(f.metadata.num_row_groups):
        for i, r in enumerate(f.read_row_group(g, columns=["label", "model", "type"]).to_pylist()):
            rows.append({"config": config, "path": path, "size": size, "group": g, "row": i, **r})
    return rows


def main():
    ap = argparse.ArgumentParser()
    ap.add_argument("--out", required=True)
    ap.add_argument("--train-files", type=int, default=120)
    args = ap.parse_args()
    jobs, train = [], []
    for path, size in list_files(REPO, "core"):
        split = path.split("/")[1].split("-")[0]
        (train if split == "train" else jobs).append((split, path, size))
    jobs += train[::max(1, len(train) // args.train_files)]
    jobs += [("reddit", *f) for f in list_files(REPO, "reddit")]
    jobs += [("t2i", *f) for f in list_files(REPO, "supplement/t2i/2026-11")]
    start = time.time()
    with ThreadPoolExecutor(24) as pool:
        rows = [r for part in pool.map(index_file, jobs) for r in part]
    pq.write_table(pa.Table.from_pylist(rows), args.out)
    print(f"{len(jobs)} files, {len(rows)} rows in {time.time() - start:.0f}s")
    for config in ("train", "validation", "test", "reddit", "t2i"):
        n = Counter((r["label"], r["model"]) for r in rows if r["config"] == config)
        print(f"\n{config}: {sum(n.values())} rows, {len(n)} sources")
        print("  " + ", ".join(f"{m}[{lab[0]}] {c}" for (lab, m), c in n.most_common(90)))


if __name__ == "__main__":
    main()
