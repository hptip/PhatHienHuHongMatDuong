#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
PROJECT_ROOT="${PROJECT_ROOT:-$HOME/vault/RoadDamageDetection}"
: "${SESSION_MINUTES:?Set SESSION_MINUTES to available session minutes AFTER reserving download/shutdown time}"
EPOCHS="${EPOCHS:-5}"; BATCH="${BATCH:-16}"; DEVICE="${DEVICE:-0}"; MODELS="${MODELS:-E0 E1 E2 E3}"
read -r -a MODEL_LIST <<< "$MODELS"
START=$SECONDS
remaining(){ local t=$((SESSION_MINUTES-(SECONDS-START+59)/60)); if (( t<=0 )); then echo 'SOFT SESSION BUDGET EXHAUSTED; stop server yourself' >&2; exit 2; fi; echo "$t"; }
python code/audit_inputs.py
remaining >/dev/null
if [[ ! -f prepared/prepare_audit.json ]]; then python code/prepare.py --root "$PROJECT_ROOT" --out prepared; fi
remaining >/dev/null
if [[ ! -f weights.env ]]; then python code/locate_weights.py --root "$PROJECT_ROOT" --out weights.env; fi
source weights.env
if [[ " $MODELS " == *" E3 "* && ! -f smoke/PASS.json ]]; then
  remaining >/dev/null
  python code/pipeline.py preflight --device "$DEVICE"
  remaining >/dev/null
  python code/smoke_yolo.py --device "$DEVICE" --prepared prepared --work smoke
fi
remaining >/dev/null
python code/pipeline.py develop --epochs "$EPOCHS" --batch "$BATCH" --device "$DEVICE" --minutes "$(remaining)" --models "${MODEL_LIST[@]}" --DB_yolov8s "$DB_yolov8s" --DB_yolo26s "$DB_yolo26s" --DB_yolo26m "$DB_yolo26m"
python code/export_results.py --out RDD_EXTENDED_DEVELOPMENT_RESULTS.zip
python - <<'PY'
import json,pathlib
p=pathlib.Path('work/gate.json');print('GATE:',json.loads(p.read_text())['passed'] if p.exists() else 'HOLD/NOT_COMPLETE');print('Test has not run. Review validation results; freeze and final are separate commands. Stop rental session manually.')
PY
