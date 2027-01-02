#!/usr/bin/env bash
# The locked tests: our detector against OpenFake's own, on images never used for training or tuning.
# Run this once, when the model is final. Choosing a model by these scores would make them meaningless.
#
#   bash test_locked.sh CKPT OUT_FOLDER [extra compare.py options, such as --per-source 40]
#
# CKPT can also be `openfake`, to get only the baseline's scores. They do not depend on our model.
set -euo pipefail
cd "$(dirname "$0")"
CKPT=${1:?usage: bash test_locked.sh CKPT OUT_FOLDER}; OUT=${2:?usage: bash test_locked.sh CKPT OUT_FOLDER}; shift 2
for split in test reddit human edit; do
  for who in $(printf '%s\n' "$CKPT" openfake | uniq); do
    file=$OUT/$([ "$who" = openfake ] && echo openfake || echo ours)_$split.json
    [ -s "$file" ] && { echo "already done: $file"; continue; }
    ${PYTHON:-python} compare.py --manifest "${MANIFEST:-../data/manifest.parquet}" --baseline-dir "${BASELINE:-../data/baseline}" --split $split --detector "$who" --out "$file" "$@"
  done
done
