#!/usr/bin/env bash
# Stages student1 to student3: distil the teacher (second GPU) into the small network (first GPU).
# vit1 to vit3 and cnx1 to cnx3 do the same with networks that cost about four times as much to run; vitfast, with
# a higher learning rate, learned more slowly than vit.
# One run of 9 hours in three sessions, so a failure costs 3 hours at most and a bad run is seen early.
source kaggle/prepare.sh
part=${1: -1}; total=${HOURS:-9}
case $1 in
  student?) ARGS="--arch mobilenetv4_conv_medium --batch 128 --lr 6e-4" ;;
  vit?) ARGS="--arch vit_small_patch16_dinov3.lvd1689m --batch 96 --lr 1e-4" ;;
  vitfast?) ARGS="--arch vit_small_patch16_dinov3.lvd1689m --batch 96 --lr 3e-4" ;;
  cnx?) ARGS="--arch convnext_tiny.dinov3_lvd1689m --batch 96 --lr 1e-4" ;;
esac
for f in student.pt.resume student.pt.part; do
  if [ "$part" -gt 1 ]; then cp "$(found $f)" $OUT/; fi
done
pause=(); [ "$part" -lt 3 ] && pause=(--pause-after "$(python -c "print($total * $part / 3)")")
for try in 1 2 3; do  # after a crash, go on from the last saved state
  python train.py student $M --teacher "$(found teacher.pt)" $ARGS --steps 1000000 --hours "$total" \
    --val-every 3000 --val-limit 2500 --log-every 200 --save-every "${SAVE:-1000}" "${pause[@]}" --out $OUT/student.pt && break
  echo "== try $try failed"; [ "$try" -lt 3 ]; sleep 60  # a refused download may work a minute later
done
ls -la $OUT
