#!/usr/bin/env bash
# Stage data0, data1, data2: download one third of the training images, check them and pack them. No GPU.
set -euo pipefail
k=${1#data}; D=/tmp/data; OUT=${OUT:-/kaggle/working}; mkdir -p $D
df -h $D $OUT; nproc
python openfake_index.py --out $D/index.parquet | head -1
python openfake_pull.py --index $D/index.parquet --out $D/openfake --more 1500 --more-real 30000 --compact --shard "$k/3"
trees=(--tree "train=$D/openfake/train")
if [ "$k" = 0 ]; then  # the validation and locked sets, chosen exactly as in train_all.sh
  trees+=(--tree "val=$D/openfake/validation" --tree "dev_ood=$D/openfake/t2i" --tree "test=$D/openfake/test" --tree "reddit=$D/openfake/reddit")
fi
if [ "$k" = 1 ]; then
  python extra_real.py --out $D/extra --times 4 --compact
  trees+=(--tree "train=$D/extra/train" --tree "val=$D/extra/val" --tree "human=$D/extra/human")
fi
if [ "$k" = 2 ]; then
  curl -sSfL -o $D/coco.zip http://images.cocodataset.org/zips/val2017.zip && unzip -q $D/coco.zip -d $D/coco
  trees+=(--source "coco:real:$D/coco/val2017:train")
fi
python clean.py "${trees[@]}" --pack "$OUT/$1.bin" --workers "$(nproc)"
ls -la "$OUT"
