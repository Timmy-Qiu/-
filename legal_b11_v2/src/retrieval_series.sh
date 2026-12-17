#!/usr/bin/env bash
set -euo pipefail
source /projects/qty/legal_b11_v2/env.sh
for corpus in laws laws_cases; do
  meta=bm25_word
  if [[ "$corpus" == laws_cases ]]; then meta=bm25_cases; fi
  while [[ ! -s "$W/manifests/$meta.json" ]]; do sleep 20; done
  bash "$W/src/gpu.sh" "$PY" -u "$W/src/dense.py" --corpus "$corpus" >> "$W/logs/dense_$corpus.log" 2>&1
  bash "$W/src/gpu.sh" "$PY" -u "$W/src/retrieval_eval.py" --split dev --corpus "$corpus" >> "$W/logs/retrieval_dev_$corpus.log" 2>&1
done
