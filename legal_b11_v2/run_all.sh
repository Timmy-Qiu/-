#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")"
source ./env.sh
exec "$PY" -u "$W/src/pipeline.py" "$@"
