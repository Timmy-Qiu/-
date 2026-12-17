#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
dir=${1:?test2 or test3}
for stage in sft cpt cpt_sft dpo; do
  if [[ -s "$dir/checkpoints/smoke_$stage/complete.json" ]]; then continue; fi
  test1/.venv/bin/python shared/scripts/experiment.py "$dir" smoke --stage "$stage" >> "$dir/logs/smoke_$stage.log" 2>&1
done
test1/.venv/bin/python shared/scripts/experiment.py "$dir" probe --stage dpo --rag --question '计算 3 + 4，只回答整数。' > "$dir/logs/reload.log" 2>&1
