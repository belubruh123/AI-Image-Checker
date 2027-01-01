#!/usr/bin/env bash
# Stage student: distil the teacher (second GPU) into the small network (first GPU).
source kaggle/prepare.sh
python train.py student $M --teacher "$(found teacher.pt)" --batch 128 --lr 6e-4 --steps 1000000 --hours "${HOURS:-9}" \
  --val-every 3000 --val-limit 2500 --log-every 200 --out $OUT/student.pt
