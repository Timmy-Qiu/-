import datetime,fcntl,json,os,socket,subprocess,sys,time,uuid
from pathlib import Path
W=Path(os.environ['W'])
def record(**fields):
    with (W/'logs/jobs.jsonl').open('a') as f:
        fcntl.flock(f,fcntl.LOCK_EX)
        f.write(json.dumps(fields,ensure_ascii=False)+'\n')
if __name__=='__main__':
    job=uuid.uuid4().hex;begin=time.monotonic();cmd=sys.argv[1:];gpu=os.environ['CUDA_VISIBLE_DEVICES']
    record(job=job,status='RUNNING',utc=datetime.datetime.now(datetime.UTC).isoformat(),host=socket.gethostname(),gpu=gpu,logical_gpu=0,cmd=cmd)
    try:rc=subprocess.run(cmd).returncode
    except BaseException:
        record(job=job,status='FAILED',gpu=gpu,wall_seconds=time.monotonic()-begin);raise
    elapsed=time.monotonic()-begin
    record(job=job,status='DONE' if rc==0 else 'FAILED',utc=datetime.datetime.now(datetime.UTC).isoformat(),gpu=gpu,exit_code=rc,wall_seconds=elapsed,gpu_hours=elapsed/3600)
    sys.exit(rc)
