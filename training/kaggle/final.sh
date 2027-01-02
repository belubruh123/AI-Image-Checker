#!/usr/bin/env bash
# Stage final: compare the student before and after post-training on whole development images.
source kaggle/prepare.sh
for name in student post; do
  python calibrate.py $M --limit 2500 --ckpt "$(found $name.pt)" --out $OUT/final_$name.pt
done
