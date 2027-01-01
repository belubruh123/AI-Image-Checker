#!/usr/bin/env bash
# Stage post: train on the images the student still gets wrong, then set the decision threshold.
source kaggle/prepare.sh
python train.py mine $M --ckpt "$(found student.pt)" --out $OUT/hard.parquet
for try in 1 2 3; do  # after a crash, go on from the last saved state
  python train.py student $M --init "$(found student.pt)" --hard $OUT/hard.parquet --teacher "$(found teacher.pt)" --alpha 0.4 \
    --batch 128 --lr 1.5e-4 --steps 1000000 --hours "${HOURS:-4}" --val-every 2000 --val-limit 2500 --log-every 200 \
    --save-every "${SAVE:-1000}" --out $OUT/post.pt && break
  echo "== try $try failed"; [ "$try" -lt 3 ]; sleep 60  # a refused download may work a minute later
done
python calibrate.py $M --limit 2500 --ckpt $OUT/post.pt --out $OUT/final.pt
