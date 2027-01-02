#!/usr/bin/env bash
# Stage locked: the final test against OpenFake's detector. Run it once.
# Stage baseline: only the part of OpenFake's detector, which can run before our model is final.
CHOSEN=post  # student or post, whichever did better in stage final
source kaggle/prepare.sh
mkdir -p baseline
for f in config.json model.safetensors; do curl -sSfL -o baseline/$f https://huggingface.co/bendavidsteel/openfake-swinv2-base/resolve/main/$f; done
mkdir -p $OUT/locked; find -L $IN -name 'openfake_*.json' -exec cp {} $OUT/locked/ \;  # from stage baseline
who=$([ "$1" = baseline ] && echo openfake || found final_$CHOSEN.pt)
MANIFEST=$D/manifest.parquet BASELINE=baseline bash test_locked.sh "$who" $OUT/locked --workers "$(nproc)"
