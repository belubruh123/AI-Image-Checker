#!/usr/bin/env bash
# Stages student1 to student3: distil the teacher (second GPU) into the small network (first GPU).
# One run of 9 hours in three sessions, so a failure costs 3 hours at most and a bad run is seen early.
source kaggle/prepare.sh
part=${1#student}; total=${HOURS:-9}
for f in student.pt.resume student.pt.part; do
  if [ "$part" -gt 1 ]; then cp "$(found $f)" $OUT/; fi
done
pause=(); [ "$part" -lt 3 ] && pause=(--pause-after "$(python -c "print($total * $part / 3)")")
for try in 1 2 3; do  # after a crash, go on from the last saved state
  python train.py student $M --teacher "$(found teacher.pt)" --batch 128 --lr 6e-4 --steps 1000000 --hours "$total" \
    --val-every 3000 --val-limit 2500 --log-every 200 --save-every "${SAVE:-1000}" "${pause[@]}" --out $OUT/student.pt && break
  echo "== try $try failed"; [ "$try" -lt 3 ]; sleep 60  # a refused download may work a minute later
done
ls -la $OUT
