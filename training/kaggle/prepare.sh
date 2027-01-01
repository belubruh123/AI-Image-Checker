# Sourced by the GPU stages: packages, and the packed images next to their manifest on the local disk.
set -euo pipefail
OUT=${OUT:-/kaggle/working}; IN=${IN:-/kaggle/input}; D=/tmp/data; mkdir -p $D
nvidia-smi --query-gpu=name,memory.total --format=csv,noheader || true
pip install -q "timm==1.0.32" --no-deps
cp "$(find -L $IN -name manifest.parquet | head -1)" $D/
need=$(find -L $IN -name 'data[0-9].bin' -printf '%s\n' | awk '{s+=$1} END {print int(s/1e9)+5}')
room=$(df --output=avail -BG $D | tail -1 | tr -dc 0-9)
echo "images: $need GB, local disk: $room GB free"
for f in $(find -L $IN -name 'data[0-9].bin'); do  # copied when they fit, because the input disk is slower
  if [ "$room" -gt "$need" ]; then cp "$f" $D/; else ln -sf "$f" $D/; fi
done
M="--manifest $D/manifest.parquet --workers $(nproc)"
found() { find -L $IN -name "$1" | head -1; }
