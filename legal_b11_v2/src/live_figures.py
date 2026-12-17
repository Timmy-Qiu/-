"""Refresh the local dashboard when the saved validation checkpoint changes."""
from training_paths import training_files
import hashlib
import os
from pathlib import Path
import subprocess

W=Path(os.environ['W'])
def main():
    state=hashlib.sha256()
    for p in training_files('last.json'):
        state.update(str(p.relative_to(W)).encode())
        state.update(p.read_bytes())
    for p in sorted((W/'results/dev').glob('*/*/*/*/complete.json')):
        state.update(str(p.relative_to(W)).encode());state.update(p.read_bytes())
    for filename in ('pilot_scales.json','rerank_cases_cpu_dev_summary.json','metrics.csv'):
        p=W/'results'/filename
        if p.exists():state.update(str(p.stat().st_mtime_ns).encode())
    marker=W/'logs/live_figures.digest'
    if marker.exists() and marker.read_text()==state.hexdigest():
        return
    with (W/'logs/live_figures.log').open('a') as log:
        for script in ('dev_panel_score.py','budget.py','training_cost.py','figures.py','check_ui.py','verify_delivery.py'):
            options=['--progress'] if script=='verify_delivery.py' else []
            subprocess.run([os.environ['PY'],W/'src'/script,*options],stdout=log,stderr=subprocess.STDOUT,check=True)
    marker.write_text(state.hexdigest())

if __name__=='__main__':main()
