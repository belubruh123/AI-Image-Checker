#!/usr/bin/env bash
# Stage locked: the final test against OpenFake's detector. Run it once.
# Stage baseline: only the part of OpenFake's detector, which can run before our model is final.
source kaggle/prepare.sh
mkdir -p baseline
for f in config.json model.safetensors; do curl -sSfL -o baseline/$f https://huggingface.co/bendavidsteel/openfake-swinv2-base/resolve/main/$f; done
mkdir -p $OUT/locked; find -L $IN -name 'openfake_*.json' -exec cp {} $OUT/locked/ \;  # from stage baseline
if [ "$1" = baseline ]; then who=openfake; else
  # The numbers come from calibrate.py on the development images, see there.
  python calibrate.py --ckpt "$(found post.pt)" --set 2.32 -0.09 --out $OUT/final.pt; who=$OUT/final.pt
fi
MANIFEST=$D/manifest.parquet BASELINE=baseline bash test_locked.sh "$who" $OUT/locked --workers "$(nproc)"
