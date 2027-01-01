#!/usr/bin/env bash
# Stage teacher: DINOv3-L with LoRA on both GPUs, then its score next to OpenFake's detector on development images.
source kaggle/prepare.sh
python train.py teacher $M --arch vit_large_patch16_dinov3.lvd1689m --batch 32 --steps 100000 --hours "${HOURS:-6}" \
  --val-every 2000 --val-limit 2000 --log-every 100 --out $OUT/teacher.pt
mkdir -p baseline
for f in config.json model.safetensors; do curl -sSfL -o baseline/$f https://huggingface.co/bendavidsteel/openfake-swinv2-base/resolve/main/$f; done
for who in $OUT/teacher.pt openfake; do
  python compare.py $M --split val+dev_ood --detector $who --baseline-dir baseline --per-source 60 \
    --conditions screen web recapture refrequency noise --out $OUT/dev_$(basename $who .pt).json
done
