#!/usr/bin/env bash
set -euo pipefail
source /projects/qty/legal_b11_v2/env.sh
while true; do
  "$PY" "$W/src/status.py"
  "$PY" "$W/src/transfer.py"
  if [[ -f "$W/reports/delivery.complete.json" ]]; then break; fi
  sleep 60
done
