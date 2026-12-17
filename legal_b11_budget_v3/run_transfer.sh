#!/bin/bash
set -euo pipefail
cd "$(dirname "$0")"
umask 077
while tmux has-session -t '=b11v3_p1' 2>/dev/null; do sleep 40; done
../test1/.venv/bin/python - <<'PY'
import json
z=json.load(open('../report/test3_b11_budget/acceptance.json'))
assert all(z[k]=='DONE' for k in ('automated_P0','P1','P2'))
assert json.load(open('logs/extension_state.json'))=={'priority':'P2','status':'DONE'}
PY
tmux new-session -d -s b11v3_law_log 'umask 077; sleep 30; ./run monitor watch >>logs/law-monitor.log 2>&1'
./run lawbench queue
./run summarize
./run package
