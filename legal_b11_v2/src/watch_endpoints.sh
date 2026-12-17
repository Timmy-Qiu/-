#!/usr/bin/env bash
set -euo pipefail
cd /projects/qty/legal_b11_v2
source env.sh
exec 8>logs/interim-refresh.lock
flock -n 8 || exit 0
last=''
while [[ ! -e reports/delivery.complete.json ]]; do
  current=$(find results/test -type f -name complete.json -print0 | sort -z | xargs -0 -r sha256sum | sha256sum)
  if [[ "$current" != "$last" ]]; then
    date -Is
    "$PY" src/interim_endpoints.py
    last=$current
  fi
  sleep 300
done
