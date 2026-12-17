#!/usr/bin/env bash
set -euo pipefail
cd /projects/qty/legal_b11_v2
source env.sh
root=branches/cpt_full/checkpoints/test2/cpt/130b280e69fcc647
for milestone in {100..2200..100} 2260; do
  while ! rg -q "\"step\": $milestone," "$root/events.jsonl"; do
    if [[ -f "$root/complete.json" ]]; then echo "missing $milestone"; exit 1; fi
    sleep 20
  done
  printf -v step_dir "step-%06d" "$milestone"
  if [[ ! -s "manifests/ckpt_${root##*/}_${step_dir}.json" ]]; then
    "$PY" src/inspect_checkpoint.py "$root/${step_dir}"
  fi
  date -Is
  rg "\"step\": $milestone," "$root/events.jsonl"
done
