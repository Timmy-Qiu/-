#!/usr/bin/env bash
set -euo pipefail
source /projects/qty/legal_b11_v2/env.sh
while [[ $(find "$W/raw/cases/workspace/cases" -type f -name '*.md' |wc -l) -lt 5580 ]]; do sleep 20; done
for file in other_sources unify prepare; do
  opts=()
  if [[ "$file" == other_sources ]]; then opts=(cases); fi
  "$PY" -u "$W/src/$file.py" "${opts[@]}" > "$W/logs/${file}_combined.log" 2>&1
done
for scale in test2 test3; do "$PY" "$W/src/encode_sft.py" --scale "$scale" > "$W/logs/encode_$scale.log" 2>&1; done
