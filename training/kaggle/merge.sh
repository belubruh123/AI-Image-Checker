#!/usr/bin/env bash
# Stage merge: drop duplicates across all packed parts and write the manifest. No GPU.
set -euo pipefail
OUT=${OUT:-/kaggle/working}; IN=${IN:-/kaggle/input}
python clean.py --merge $(find -L $IN -name 'data[0-9].parquet' | sort) --out $OUT/manifest.parquet
