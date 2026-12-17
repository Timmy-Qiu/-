#!/usr/bin/env bash
set -euo pipefail
source /projects/qty/legal_b11_v2/env.sh
for scale in test2 test3; do
  for mode in interrupt resume formal; do
    args=()
    case "$mode" in
      interrupt) args=(--smoke --stop-after 1);;
      resume) args=(--smoke);;
    esac
    bash "$W/src/gpu.sh" "$PY" -u "$W/src/train_lm.py" --scale "$scale" --stage cpt "${args[@]}" >> "$W/logs/$scale-cpt-$mode.log" 2>&1
  done
done
