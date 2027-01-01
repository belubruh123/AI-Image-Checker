#!/usr/bin/env bash
# The full pipeline: data -> teacher -> distillation -> post-training -> export. Then run test_locked.sh once.
#
#   bash train_all.sh gpu     NVIDIA GPU with 12 GB or more: trains a DINOv3-L teacher, then a long distillation
#   bash train_all.sh cpu     4-core machine: distils from the recorded answers of OpenFake's own detector
#
# Finished steps are skipped, so it can be stopped and restarted.
set -euo pipefail
cd "$(dirname "$0")"
PROFILE=${1:?usage: bash train_all.sh gpu|cpu}
DATA=../data
RUN=$DATA/run_$PROFILE
MANIFEST=$DATA/manifest.parquet
PY=${PYTHON:-python}
mkdir -p "$RUN"

STUDENT=mobilenetv4_conv_medium
case $PROFILE in
  gpu) TEACHER=vit_large_patch16_dinov3.lvd1689m; T_ARGS="--steps 8000 --batch 32 --val-every 1000"
       S_ARGS="--steps 40000 --batch 64 --val-every 2000 --lr 4e-4"
       P_ARGS="--steps 10000 --batch 64 --val-every 1000"; WORKERS=$(nproc); DISTIL="--teacher $RUN/teacher.pt" ;;
  cpu) S_ARGS="--steps 6000 --batch 24 --val-every 1000 --val-limit 900 --lr 1.5e-4 --beta 1.0 --log-every 50 --save-every 200"
       P_ARGS="--steps 1500 --batch 24 --val-every 500 --val-limit 900 --log-every 50 --save-every 200"
       WORKERS=2; DISTIL="--targets $DATA/targets" ;;
  *) echo "unknown profile: $PROFILE"; exit 1 ;;
esac

step() { # step OUTPUT COMMAND...
  local out=$1; shift
  if [ -s "$out" ]; then echo "== skip, already done: $out"; return; fi
  echo "== $(date +%T) making $out"; "$@"
}

step $DATA/openfake_index.parquet $PY openfake_index.py --out $DATA/openfake_index.parquet
step $DATA/openfake/.done bash -c "$PY openfake_pull.py --index $DATA/openfake_index.parquet --out $DATA/openfake && date > $DATA/openfake/.done"
step $DATA/extra/.done bash -c "$PY extra_real.py --out $DATA/extra && date > $DATA/extra/.done"
COCO=(); [ -d $DATA/real_coco/val2017 ] && COCO=(--source "coco:real:$DATA/real_coco/val2017:train")
step $MANIFEST $PY clean.py "${COCO[@]}" \
  --tree train=$DATA/openfake/train --tree val=$DATA/openfake/validation --tree dev_ood=$DATA/openfake/t2i \
  --tree test=$DATA/openfake/test --tree reddit=$DATA/openfake/reddit \
  --tree train=$DATA/extra/train --tree val=$DATA/extra/val --tree human=$DATA/extra/human --out $MANIFEST
step $DATA/styles.txt bash -c "$PY style.py --manifest $MANIFEST | tee $DATA/styles.txt"

if [ "$PROFILE" = gpu ]; then
  step "$RUN/teacher.pt" $PY train.py teacher --manifest $MANIFEST --arch $TEACHER --workers $WORKERS $T_ARGS --out "$RUN/teacher.pt"
else
  step $DATA/targets/.done bash -c "$PY teach.py --manifest $MANIFEST --out $DATA/targets && date > $DATA/targets/.done"
fi
step "$RUN/student.pt" $PY train.py student --manifest $MANIFEST --arch $STUDENT $DISTIL --workers $WORKERS $S_ARGS --out "$RUN/student.pt"
step "$RUN/hard.parquet" $PY train.py mine --manifest $MANIFEST --ckpt "$RUN/student.pt" --workers $WORKERS --out "$RUN/hard.parquet"
step "$RUN/post.pt" $PY train.py student --manifest $MANIFEST --arch $STUDENT --init "$RUN/student.pt" --hard "$RUN/hard.parquet" \
  $DISTIL --alpha 0.4 --lr 5e-5 --workers $WORKERS $P_ARGS --out "$RUN/post.pt"
step "$RUN/final.pt" $PY calibrate.py --manifest $MANIFEST --ckpt "$RUN/post.pt" --workers $WORKERS --out "$RUN/final.pt"
step "$RUN/model.onnx" $PY train.py export --ckpt "$RUN/final.pt" --out "$RUN/model.onnx"
echo "done: $RUN/model.onnx"
