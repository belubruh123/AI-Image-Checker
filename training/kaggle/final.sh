#!/usr/bin/env bash
# Stage final: set the decision threshold of the student before and after post-training, and score both on
# development images. The better one goes into CHOSEN in locked.sh.
source kaggle/prepare.sh
for name in student post; do
  python calibrate.py $M --limit 2500 --ckpt "$(found $name.pt)" --out $OUT/final_$name.pt
done
