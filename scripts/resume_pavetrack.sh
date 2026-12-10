#!/usr/bin/env bash
# New helper; do not print URL or store it in Git.
set -euo pipefail
: "${PAVETRACK_URL:?Set PAVETRACK_URL in current shell; see docs/JUPYTER.md}"
DIR="${PAVETRACK_DIR:-$HOME/vault/RoadDamageDetection/datasets/PaveTrack}"
mkdir -p "$DIR"
cd "$DIR"
EXPECTED=30216743589
FILE=PaveTrack_OD.zip
HEADER=$(mktemp)
PROBE=$(mktemp)
trap 'rm -f "$HEADER" "$PROBE"' EXIT
curl -LsS --fail --range 0-1023 --max-filesize 1048576 --max-time 30 -D "$HEADER" -o "$PROBE" "$PAVETRACK_URL"
python - "$HEADER" "$PROBE" "$FILE" <<'PY'
import re,sys,os
from pathlib import Path
h=Path(sys.argv[1]).read_text(errors="replace").lower()
p=Path(sys.argv[2]).read_bytes()
f=Path(sys.argv[3])
assert re.search(r"http/[^ ]+ 206\b",h), "Expected GET 206"
assert re.search(r"content-range:\s*bytes 0-1023/30216743589\b",h), "Unexpected source size or range"
assert re.search(r'etag:\s*"67d15013-7090eeaa5"',h), "ETag changed or missing; preserve partial file and check source"
assert p.startswith(b"PK\x03\x04"), "Source not a normal ZIP"
if f.exists():
    assert f.stat().st_size<=30216743589, "Local file larger than source"
    with f.open("rb") as handle:
        b=handle.read(1024)
    assert b==p[:len(b)], "Partial file does not match source"
    print("Existing bytes:",f.stat().st_size)
print("Range, size, ETag and ZIP prefix passed.")
PY
N=$(stat -c %s "$FILE" 2>/dev/null || echo 0)
if [[ "$N" -eq "$EXPECTED" ]]; then echo "Already full size. Inspect ZIP."; exit 0; fi
df -h .
echo "Remaining bytes: $((EXPECTED-N))"
echo "Ctrl+C to pause; ensure token budget first."
curl -L --fail --retry 5 --retry-delay 5 --connect-timeout 30 \
  -H 'If-Range: "67d15013-7090eeaa5"' -C - -o "$FILE" "$PAVETRACK_URL"
[[ "$(stat -c %s "$FILE")" == "$EXPECTED" ]] || { echo 'Incomplete download'; exit 2; }
echo "Full size reached; inspect ZIP before extracting."
