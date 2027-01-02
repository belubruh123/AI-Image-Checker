#!/usr/bin/env bash
# Stages merge2 and merge3: add the newer generators of data6 and data7. Styles that are already known are kept.
set -euo pipefail
OUT=${OUT:-/kaggle/working}; IN=${IN:-/kaggle/input}; D=/tmp/data; mkdir -p $D
for f in $(find -L $IN -name 'data[0-9].bin'); do ln -sf "$f" $D/; done
python clean.py --merge $(find -L $IN -name 'data[0-9].parquet' | sort) --drop pexels --out $D/manifest.parquet
python - $D/manifest.parquet "$(find -L $IN -name manifest.parquet | head -1)" <<'E'
import sys
import pyarrow as pa, pyarrow.parquet as pq
new, old = pq.read_table(sys.argv[1]), pq.read_table(sys.argv[2], columns=["path", "style"]).to_pydict()
known = dict(zip(old["path"], old["style"]))
style = [known.get(p, "") for p in new["path"].to_pylist()]
print(f"{style.count('')} pictures need a style")
pq.write_table(new.append_column("style", pa.array(style)), sys.argv[1])
E
python style.py --manifest $D/manifest.parquet --workers "$(nproc)"
cp $D/manifest.parquet $OUT/
