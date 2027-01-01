#!/usr/bin/env bash
# Stage post: train on the images the student still gets wrong, and export.
source kaggle/prepare.sh
python train.py mine $M --ckpt "$(found student.pt)" --out $OUT/hard.parquet
python train.py student $M --init "$(found student.pt)" --hard $OUT/hard.parquet --teacher "$(found teacher.pt)" --alpha 0.4 \
  --batch 128 --lr 1.5e-4 --steps 1000000 --hours "${HOURS:-4}" --val-every 2000 --val-limit 2500 --log-every 200 --out $OUT/post.pt
