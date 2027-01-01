#!/usr/bin/env bash
# Stage locked: the final test against OpenFake's detector. Run it once.
source kaggle/prepare.sh
mkdir -p baseline
for f in config.json model.safetensors; do curl -sSfL -o baseline/$f https://huggingface.co/bendavidsteel/openfake-swinv2-base/resolve/main/$f; done
MANIFEST=$D/manifest.parquet BASELINE=baseline bash test_locked.sh "$(found final.pt)" $OUT/locked --workers "$(nproc)"
