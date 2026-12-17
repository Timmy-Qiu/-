#!/bin/bash
# Wait for the one active private queue. Never start an additional GPU job while it runs.
set -euo pipefail
cd "$(dirname "$0")"
umask 077
flock logs/queue.lock true
./run summarize
./run package
../test1/.venv/bin/python -B - <<'PY'
import json
a=json.load(open('../report/test3_b11_budget/acceptance.json'))
assert a['automated_P0']=='DONE' and a['core_predictions']==10206
PY
./run extensions all
./run summarize
./run package
