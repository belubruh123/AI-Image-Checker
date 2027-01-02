#!/usr/bin/env bash
# Run a finished program the way people get it: it must find its model and classify a picture. Reports the speed.
#   bash tests/package.sh PROGRAM [--model FILE]
set -uo pipefail
run() {
  out=$("$@" 2>&1) && return
  code=$?
  echo "::error title=The program failed with exit code $code::$(printf '%s' "$out" | tail -c 1500 | tr '\r\n' ' ;')"
  exit 1
}
run "$@" --image tests/picture.jpg
echo "$out"
if [[ "$out" != *'"p_ai":'* ]]; then echo "::error title=No verdict::$(printf '%s' "$out" | tr '\r\n' ' ;')"; exit 1; fi
verdict=$out
run "$@" --bench tests/picture.jpg
echo "::notice title=Speed on $(uname -sm)::$(printf '%s;%s' "$verdict" "$out" | tr '\r\n' ' ;')"
