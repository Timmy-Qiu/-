#!/usr/bin/env bash
set -euo pipefail
cd "$(dirname "$0")/../.."
python3 shared/scripts/formal.py --gpu-hours 1 --deployment-validation
python3 shared/scripts/deployment.py
python3 shared/scripts/time_report.py
test1/.venv/bin/python shared/scripts/figures.py
python3 shared/scripts/final_report.py
python3 shared/scripts/verify_results.py > reports/verification.json
