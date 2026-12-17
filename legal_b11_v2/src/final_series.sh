#!/usr/bin/env bash
set -euo pipefail
source /projects/qty/legal_b11_v2/env.sh
complete() { compgen -G "$W/checkpoints/$1/$2/*/complete.json" >/dev/null; }
for scale in test2 test3; do
  for stage in cpt sft cpt_sft dpo grpo dpo_grpo sft_grpo; do
    while ! complete "$scale" "$stage"; do sleep 60; done
  done
done
while [[ ! -s "$W/results/retriever_selection.json" ]]; do sleep 60; done
"$PY" "$W/src/lock.py"
"$W/run_all.sh" --only retrieval-test --resume
for scale in test2 test3 test1; do "$W/run_all.sh" --only evaluate --scale "$scale" --resume; done
"$W/run_all.sh" --only score
"$W/run_all.sh" --only report
"$PY" "$W/src/verify_delivery.py" --check-original
