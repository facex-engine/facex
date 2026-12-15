#!/usr/bin/env bash
# Fetch the pinned test models and prepare a clean reference checkout.
set -euo pipefail
dir=${RUNNER_TEMP:?}
if [[ ! -f "$dir/edgeface_xs_fp32.bin" ]]; then
    curl -fsSL --retry 3 https://github.com/facex-engine/facex/releases/download/v1.0.0/edgeface_xs_fp32.bin -o "$dir/edgeface_xs_fp32.bin"
fi
echo "d23f7b3cf8bcda5e451b48cf012e7dc6c4963d5703fafb8893f956d0203691d8  $dir/edgeface_xs_fp32.bin" | sha256sum -c
python3 -m pip install numpy==2.3.5 onnx==1.18.0
curl -fsSL --retry 3 https://media.githubusercontent.com/media/opencv/opencv_zoo/f12e12798e8314f7c074a6656816c048dcc95b7a/models/face_detection_yunet/face_detection_yunet_2023mar.onnx -o "$dir/yunet.onnx"
echo "8f2383e4dd3cfbb4553ea8718107fc0423210dc964f9f4280604804ed2552fa4  $dir/yunet.onnx" | sha256sum -c
python3 tools/export_yunet_weights.py "$dir/yunet.onnx" "$dir/yunet.bin"
echo "bf2a36bd1a3be7310a1062a22726a089bfee79c29b3cac16e3ffe568d4433d69  $dir/yunet.bin" | sha256sum -c
base=293526a74c78d47bb795deddb410a4ea41ffc07d
git fetch --no-tags --depth=1 origin "$base"
mkdir -p "$dir/clean-main"
git archive "$base" include src | tar -x -C "$dir/clean-main"
