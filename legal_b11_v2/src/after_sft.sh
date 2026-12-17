#!/usr/bin/env bash
set -euo pipefail
source /projects/qty/legal_b11_v2/env.sh
while ! compgen -G "$W/checkpoints/test2/sft/*/complete.json" >/dev/null; do sleep 60; done
parent="$(PYTHONPATH="$W/src" "$PY" -c 'from series import checkpoint; print(checkpoint("test2","sft",7))')"
bash "$W/src/gpu.sh" "$PY" -u "$W/src/resume_check.py" --scale test2 --parent "$parent"
bash "$W/src/gpu.sh" "$PY" -u "$W/src/clean_predict.py" --scale test2 --parent "$parent"
