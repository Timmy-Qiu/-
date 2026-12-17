#!/usr/bin/env bash
set -euo pipefail
source /projects/qty/legal_b11_v2/env.sh
# First give the primary CPT job a chance to initialize on this shared host.
while ! compgen -G "$W/checkpoints/test2/cpt/*/events.jsonl" >/dev/null; do sleep 20; done
exec bash "$W/src/retrieval_series.sh"
