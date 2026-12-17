"""Execute the approved additional GPU-hour budget on one device, retaining a wall-time ledger."""
import argparse
import fcntl
import json
import os
import signal
import subprocess
import time
from pathlib import Path

root = Path(__file__).resolve().parents[2]
parser = argparse.ArgumentParser()
parser.add_argument("--gpu-hours", required=True, type=float)
parser.add_argument("--deployment-validation",action="store_true")
parser.add_argument("--directory",choices=["test2","test3"],help="Run only the selected directory while sharing the global ledger")
parser.add_argument("--baseline-only",action="store_true")
args = parser.parse_args()
if not (0 < args.gpu_hours < float("inf")):
    parser.error("GPU hours must be positive and finite")
ledger = root/"reports/formal_ledger.jsonl"
lock = (root/"reports/.formal.lock").open("a")
fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
history = [json.loads(s) for s in ledger.read_text().splitlines()] if ledger.exists() else []
spent = sum(e["seconds"] for e in history)
jobs = [(d,"train","sft") for d in ("test2","test3")] + [(d,"baseline",None) for d in ("test2","test3")]
if not args.baseline_only:
    for directory in ("test2","test3"):
        jobs.extend((directory,"train",s) for s in ("cpt","cpt_sft","dpo"))
        jobs.extend((directory,a,None) for a in ("val","test"))
    jobs.extend((d,"heldout","base") for d in ("test2","test3","test1"))
if args.deployment_validation:
    jobs=[(d,"deploy_val",None) for d in ("test2","test3","test1")]
python = str(root/"test1/.venv/bin/python")
env = dict(os.environ, OPENBLAS_NUM_THREADS="1",OMP_NUM_THREADS="2")
for directory,action,stage in jobs:
    if args.directory and directory != args.directory:
        continue
    key = [directory,action,stage]
    if any(e["job"]==key and e["returncode"]==0 for e in history):
        continue
    remaining = args.gpu_hours*3600 - spent
    if remaining <= 1:
        raise SystemExit("Budget exhausted")
    cmd = [python,str(root/"shared/scripts/experiment.py"),directory,action]
    if stage:
        cmd += ["--stage",stage]
    start = time.monotonic()
    with (root/directory/"logs"/f"matrix_{action}_{stage or 'all'}.log").open("a") as log:
        proc = subprocess.Popen(cmd,stdout=log,stderr=subprocess.STDOUT,env=env,start_new_session=True)
        try:
            code = proc.wait(timeout=remaining)
        except (subprocess.TimeoutExpired,KeyboardInterrupt):
            os.killpg(proc.pid,signal.SIGTERM)
            code = proc.wait()
    seconds = time.monotonic()-start
    with ledger.open("a") as stream:
        stream.write(json.dumps(dict(job=key,seconds=seconds,returncode=code))+"\n")
    spent += seconds
    if code:
        raise SystemExit(f"Job {key} stopped ({code})")
