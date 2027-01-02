#!/usr/bin/env bash
# Stages data0 to data5: download a part of the images, check them and pack them. No GPU.
#   data0, data1, data2   a third each of the OpenFake training pictures; data0 also brings its validation and locked sets
#   data3, data4          dated human-made photos; dated human-made art, anime, games and screenshots
#   data5                 real photos edited by AI
#   data6, data7          pictures from newer generators
set -euo pipefail
k=${1#data}; D=/tmp/data; OUT=${OUT:-/kaggle/working}; mkdir -p $D
df -h $D $OUT; nproc
trees=()
case $k in
  0|1|2)
    python openfake_index.py --out $D/index.parquet | head -1
    python openfake_pull.py --index $D/index.parquet --out $D/openfake --more 1500 --more-real 30000 --compact --shard "$k/3"
    trees+=(--tree "train=$D/openfake/train") ;;
  3) python extra_real.py --out $D/extra --times 5 --compact --only photo photo_large photo_2k ;;
  4) python extra_real.py --out $D/extra --times 7 --compact --only painting card_art pokemon_card anime_frame anime_art \
       game_screen app_screen infographic ;;
  5) python edits.py --out $D/extra --times 4 ;;
  6) python newer_ai.py --out $D/extra ;;
  7) python newer_ai.py --out $D/extra --only posts_more ;;
esac
if [ "$k" = 0 ]; then  # chosen exactly as in train_all.sh
  trees+=(--tree "val=$D/openfake/validation" --tree "dev_ood=$D/openfake/t2i" --tree "test=$D/openfake/test" --tree "reddit=$D/openfake/reddit")
fi
if [ "$k" = 2 ]; then
  curl -sSfL -o $D/coco.zip http://images.cocodataset.org/zips/val2017.zip && unzip -q $D/coco.zip -d $D/coco
  trees+=(--source "coco:real:$D/coco/val2017:train")
fi
for split in train val human edit; do
  if [ -d "$D/extra/$split" ]; then trees+=(--tree "$split=$D/extra/$split"); fi
done
python clean.py "${trees[@]}" --pack "$OUT/$1.bin" --workers "$(nproc)"
ls -la "$OUT"
