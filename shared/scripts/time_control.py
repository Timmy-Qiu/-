"""Compare latest committed SFT snapshots after equal process-wall GPU allocations."""
import argparse
import fcntl
import json
import os
from pathlib import Path
import signal
import subprocess
import sys
import time

root=Path(__file__).resolve().parents[2]
script=Path(__file__).resolve()
p=argparse.ArgumentParser()
p.add_argument("--worker",choices=["train","eval"])
p.add_argument("--directory",choices=["test1","test2","test3"])
p.add_argument("--gpu-hours",type=float,default=1)
args=p.parse_args()

def prepare(directory):
    parent=root/directory
    run=parent/"time_control"
    for name in ("configs","checkpoints","results","logs"):
        (run/name).mkdir(parents=True,exist_ok=True)
    for name in ("indexes","models","data"):
        if not (run/name).exists():
            (run/name).symlink_to(parent/name,target_is_directory=True)
    cfg=json.loads((parent/"configs/experiment.json").read_text())
    cfg.update(steps=4096,seconds_per_stage=3600,gpu_hours_per_chain=1)
    (run/"configs/experiment.json").write_text(json.dumps(cfg,indent=2))
    return run

if args.worker:
    # Reuse the exact primary model loader, stopping criteria and trainer.
    import runpy
    import types
    directory=args.directory
    run=prepare(directory)
    os.environ["QTY_RUN_OVERRIDE"]=str(run)
    os.environ["QTY_TIME_CONTROL"]="1"
    sys.argv=["experiment.py",directory,"train" if args.worker=="train" else "timed_eval","--stage","sft"]
    runpy.run_path(str(root/"shared/scripts/experiment.py"),run_name="__main__")
    sys.exit()

lock=(root/"reports/.formal.lock").open("a")
fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
ledger=root/"reports/formal_ledger.jsonl"
def history():
    return [json.loads(s) for s in ledger.read_text().splitlines()]

spent=sum(e["seconds"] for e in history())
if not any(e["job"][1].startswith("timed") for e in history()) and args.gpu_hours*3600-spent<1440:
    sys.exit("Remaining budget below the prespecified threshold.")
env=dict(os.environ,OPENBLAS_NUM_THREADS="1",OMP_NUM_THREADS="2")
for directory in ("test2","test3","test1"):
    run=prepare(directory)
    for action in ("train","eval"):
        job=[directory,"timed_"+action,"sft"]
        if any(e["job"]==job and e["returncode"]==0 for e in history()): continue
        remaining=args.gpu_hours*3600-sum(e["seconds"] for e in history())
        if remaining< (121 if action=="train" else 2):
            sys.exit("GPU budget exhausted.")
        deadline=120 if action=="train" else remaining-1
        start=time.monotonic()
        with (run/"logs"/(action+".log")).open("a") as log:
            proc=subprocess.Popen([str(root/"test1/.venv/bin/python"),str(script),"--worker",action,"--directory",directory],stdout=log,stderr=subprocess.STDOUT,start_new_session=True,env=env)
            try:
                code=proc.wait(timeout=deadline)
            except subprocess.TimeoutExpired:
                os.killpg(proc.pid,signal.SIGTERM)
                proc.wait()
                code=0 if action=="train" else 124
        elapsed=time.monotonic()-start
        if action=="train" and code==0:
            stage=run/"checkpoints/sft"
            snaps=sorted(stage.glob("step-[0-9][0-9][0-9][0-9]"))
            if snaps:
                v=json.loads((snaps[-1]/"metrics.json").read_text())
                v.update(allocation_seconds=120,process_seconds=elapsed)
                (stage/"complete.json").write_text(json.dumps(v,indent=2))
            else:
                code=2
        with ledger.open("a") as stream:
            stream.write(json.dumps(dict(job=job,seconds=elapsed,returncode=code))+"\n")
        if code: sys.exit(f"Job {job} failed: {code}")
