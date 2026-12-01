#!/usr/bin/env bash
set -euo pipefail
weights="$RUNNER_TEMP/yolov8n.pt"
reports="$RUNNER_TEMP/yolov8-logs"
mkdir -p "$reports"
curl --fail --silent --show-error --location --retry 3 --max-time 120 \
    --output "$weights" https://github.com/ultralytics/assets/releases/download/v8.3.0/yolov8n.pt
printf '%s  %s\n' f59b3d833e2ff32e194b5bb8e08d211dc7c5bdf144b90d2c8412c47ccfc83b36 "$weights" \
    | sha256sum -c -

# Keep the CPU export dependencies separate from the service's locked environment.
export_dir="$RUNNER_TEMP/yolov8-export"
uv venv --python 3.12 "$export_dir"
uv pip install --python "$export_dir/bin/python" --torch-backend cpu torch==2.6.0 torchvision==0.21.0
uv pip install --python "$export_dir/bin/python" \
    ultralytics==8.3.160 onnx==1.17.0 numpy==1.26.4 opencv-python==4.11.0.86
YOLO_AUTOINSTALL=false OMP_NUM_THREADS=2 "$export_dir/bin/yolo" export model="$weights" \
    format=onnx imgsz=1024 batch=1 dynamic=False simplify=False opset=12 device=cpu \
    2>&1 | tee "$reports/export.log"
model="$RUNNER_TEMP/yolov8n.onnx"
sha256sum "$model" > "$reports/model.sha256"
bash scripts/ci/service-smoke.sh compile "$model" "$reports" --yolov8
