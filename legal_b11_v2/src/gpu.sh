#!/usr/bin/env bash
set -euo pipefail
source /projects/qty/legal_b11_v2/env.sh
while true; do
  while read -r gpu; do
    exec 9>"$W/logs/card-$gpu.lock"
    if ! flock -n 9; then
      if [[ "${B11_SECOND_EVAL:-0}" != 1 || "${3:-}" != "$W/src/generate.py" ]]; then
        continue
      fi
      exec 9>"$W/logs/secondary-$gpu.lock"
      if ! flock -n 9 || ! "$PY" "$W/src/second_eval.py" "$gpu" "$3"; then
        exec 9>&-
        continue
      fi
    fi
    free_mib="$(nvidia-smi -i "$gpu" --query-gpu=memory.free --format=csv,noheader,nounits)"
    if (( free_mib >= 61440 )); then
      export CUDA_VISIBLE_DEVICES="$gpu" HF_HUB_OFFLINE=1
      nvidia-smi -i "$gpu" --query-gpu=index,uuid,name,memory.free,utilization.gpu --format=csv
      exec "$PY" "$W/src/job.py" "$@"
    fi
    exec 9>&-
  done < <(nvidia-smi --query-gpu=uuid,memory.free,utilization.gpu --format=csv,noheader,nounits | "$PY" "$W/src/card_order.py")
  date -Is
  nvidia-smi --query-gpu=index,uuid,memory.free --format=csv
  sleep 300
done
