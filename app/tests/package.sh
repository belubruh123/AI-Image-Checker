#!/usr/bin/env bash
# Run a finished program the way people get it: it must find its model and classify a picture. Reports the speed.
#   bash tests/package.sh PROGRAM
set -euo pipefail
"$1" --image tests/picture.jpg | tee /dev/stderr | grep -q '"p_ai":'
speed=$("$1" --bench tests/picture.jpg | tr '\n' ';')
echo "::notice title=Speed on $(uname -sm)::$speed"
