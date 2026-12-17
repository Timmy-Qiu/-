#!/usr/bin/env bash
set -euo pipefail
source /projects/qty/legal_b11_v2/env.sh
while [[ ! -s "$W/manifests/bm25.json" ]]; do sleep 20; done
"$PY" -u "$W/src/retrieve.py" word > "$W/logs/bm25_word.log" 2>&1
while [[ ! -s "$W/manifests/freeze.json" ]]; do sleep 20; done
"$PY" -u "$W/src/retrieve.py" cases > "$W/logs/bm25_cases.log" 2>&1
