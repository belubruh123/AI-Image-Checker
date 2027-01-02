#!/usr/bin/env bash
# Build a universal (Apple silicon + Intel) app bundle. Run on a Mac from the app folder.
set -euo pipefail
OUT=${1:-out}
APP="$OUT/AI Image Detector.app"
rustup target add aarch64-apple-darwin x86_64-apple-darwin
cargo build --profile dist --target aarch64-apple-darwin
cargo build --profile dist --target x86_64-apple-darwin
mkdir -p "$APP/Contents/MacOS"
lipo -create -output "$APP/Contents/MacOS/ai-image-detector" target/{aarch64,x86_64}-apple-darwin/dist/ai-image-detector
mkdir -p "$APP/Contents/Resources" && cp DINOv3-LICENSE.md "$APP/Contents/Resources/"
if [ -f model.onnx ]; then cp model.onnx "$APP/Contents/Resources/"; fi  # not there until the model is trained
cp macos/Info.plist "$APP/Contents/"
# An ad-hoc signature keeps the Screen Recording permission attached to this app.
codesign --force --deep --sign - "$APP"
codesign --verify --deep --strict "$APP"
if [ -f model.onnx ]; then bash tests/package.sh "$APP/Contents/MacOS/ai-image-detector"; fi
# Zipped, because artifact uploads drop the executable bit.
(cd "$OUT" && ditto -c -k --keepParent "AI Image Detector.app" ai-image-detector-macos.zip && rm -rf "AI Image Detector.app")
