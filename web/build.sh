#!/usr/bin/env bash
# Put the finished website into web/dist: plain files that any static host can serve. First: npm ci
set -euo pipefail
cd "$(dirname "$0")"
rm -rf dist && mkdir -p dist/ort
cp index.html style.css page.js worker.js detector.js dist/
cp node_modules/onnxruntime-web/dist/{ort.wasm.min.mjs,ort-wasm-simd-threaded.mjs,ort-wasm-simd-threaded.wasm} dist/ort/
cp ../app/DINOv3-LICENSE.md dist/DINOv3-LICENSE.txt
if [ -f ../app/model.onnx ]; then cp ../app/model.onnx dist/; else echo "no app/model.onnx yet: the page will say so"; fi
du -sh dist
