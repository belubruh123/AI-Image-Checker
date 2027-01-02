#!/usr/bin/env bash
# Stages teacher2 and teacher3: go on training the teacher, now with the newer generators, and score it on development images.
source kaggle/prepare.sh
python train.py teacher $M --init "$(found teacher.pt)" --lr 1e-4 --batch 32 --steps 100000 --hours "${HOURS:-3}" \
  --val-every 2000 --val-limit 2000 --log-every 100 --out $OUT/teacher.pt
python compare.py $M --split val+dev_ood --detector $OUT/teacher.pt --per-source 60 \
  --conditions web recapture --out $OUT/dev_teacher2.json
