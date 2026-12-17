#!/usr/bin/env bash
set -euo pipefail
source /projects/qty/legal_b11_v2/env.sh
while [[ ! -s "$W/processed/extra_facts_candidates.jsonl" ]] || pgrep -f "^$PY $W/src/extra_facts.py$" >/dev/null; do sleep 30; done
exec "$PY" -u "$W/src/gate_extra.py"
