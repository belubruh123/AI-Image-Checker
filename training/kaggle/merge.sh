#!/usr/bin/env bash
# Stage merge: drop duplicates across all packed parts, label every picture's style and write the manifest.
set -euo pipefail
OUT=${OUT:-/kaggle/working}; IN=${IN:-/kaggle/input}; D=/tmp/data; mkdir -p $D
for f in $(find -L $IN -name 'data[0-9].bin'); do ln -sf "$f" $D/; done
# pexels came with data0; it has no dates, so AI pictures could hide in it
python clean.py --merge $(find -L $IN -name 'data[0-9].parquet' | sort) --drop pexels --out $D/manifest.parquet
python style.py --manifest $D/manifest.parquet --workers "$(nproc)"
cp $D/manifest.parquet $OUT/
