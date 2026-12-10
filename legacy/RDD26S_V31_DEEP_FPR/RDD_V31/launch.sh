#!/usr/bin/env bash
set -u
HERE="$(cd "$(dirname "$0")" && pwd)"
if [ "$#" -lt 2 ]; then echo 'Usage: bash launch.sh V2_RESULTS.zip RoadDamageDetection_root [output_dir]'; exit 2; fi
OUT="${3:-$2/research2026/V31_FPR_results}"
mkdir -p "$OUT"
export OMP_NUM_THREADS=4 OPENBLAS_NUM_THREADS=4 MKL_NUM_THREADS=4
timeout --signal=TERM --kill-after=20s 180m python -u "$HERE/run.py" --v2 "$1" --root "$2" --out "$OUT" --minutes 170 --old-cache "$2/research2026/V3_FPR_results/cache" 2>&1 | tee "$OUT/launcher.log"
CODE=${PIPESTATUS[0]}
if [ "$CODE" -eq 124 ] || [ "$CODE" -eq 137 ]; then
  python - "$OUT" <<'PY2'
import json,sys,pathlib
p=pathlib.Path(sys.argv[1])/'status.json'; s=json.loads(p.read_text()) if p.exists() else {}; s['state']='WATCHDOG_TIMEOUT'; p.write_text(json.dumps(s,indent=2))
PY2
fi
python "$HERE/report.py" "$OUT"
python - "$OUT" <<'PY'
import sys,zipfile,pathlib
p=pathlib.Path(sys.argv[1]); dst=p.parent/'RDD26S_V31_FPR_RESULTS.zip'
with zipfile.ZipFile(dst,'w',zipfile.ZIP_DEFLATED) as z:
 for f in p.rglob('*'):
  if f.is_file() and 'cache' not in f.relative_to(p).parts and not f.name.endswith('.tmp'): z.write(f,f.relative_to(p))
print(dst)
PY
exit "$CODE"
