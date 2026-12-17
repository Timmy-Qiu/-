#!/usr/bin/env bash
set -euo pipefail
source /projects/qty/legal_b11_v2/env.sh
# Additional seeds enter after the two primary scales have usable main comparisons.
while ! compgen -G "$W/checkpoints/test2/dpo_grpo/*/complete.json" >/dev/null || ! compgen -G "$W/checkpoints/test3/cpt_sft/*/complete.json" >/dev/null; do sleep 60; done
for seed in 17 42; do
  bash "$W/src/gpu.sh" "$PY" -u "$W/src/train_lm.py" --scale test2 --stage cpt --seed "$seed" >> "$W/logs/test2-cpt-$seed-formal.log" 2>&1
  "$PY" "$W/src/series.py" --scale test2 --seed "$seed" --stages sft,cpt_sft
done
for recipe in mix500 mix2k; do
  bash "$W/src/gpu.sh" "$PY" -u "$W/src/train_lm.py" --scale test2 --stage sft --recipe "$recipe" --seed 7 >> "$W/logs/test2-$recipe.log" 2>&1
done
bash "$W/src/gpu.sh" "$PY" -u "$W/src/full_branch.py" --scale test2 >> "$W/logs/test2-full-cpt.log" 2>&1
