#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
source weights.env
if [[ ! -f work/frozen/lock.json ]]; then python code/pipeline.py freeze; fi
python code/pipeline.py final --device "${DEVICE:-0}" --batch "${BATCH:-16}" --DB_yolov8s "$DB_yolov8s" --DB_yolo26s "$DB_yolo26s" --DB_yolo26m "$DB_yolo26m" --ack-historical
python code/export_results.py --out RDD_EXTENDED_FINAL_RESULTS.zip
