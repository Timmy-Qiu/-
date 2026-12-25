"""Run the complete independent course chain on one device, accounting by stage."""
from common import *
import subprocess,shutil
from slot import gpu
seed=sys.argv[1]
assert seed in ('7','42','2026')
u=os.environ['CUDA_VISIBLE_DEVICES']
for arm in 'MCPDE':
 p=Path('checkpoints')/f'4B_{arm}_{seed}'
 if (p/'done.json').exists():continue
 uid,free,util=gpu(u)
 assert u==uid and free>=22000 and shutil.disk_usage('.').free>12*2**30
 args=(['src/dose.py',seed,'timed'] if arm=='P' else ['src/budget.py',arm,seed])
 with open(f'logs/time_{arm}_{seed}','a') as out:
  start=time.monotonic()
  child=subprocess.Popen([sys.executable,'-u',*args],stdout=out,stderr=subprocess.STDOUT,env=dict(os.environ,B11V3_FREE=str(free)),close_fds=False)
  journal(Path('logs/chains.jsonl'),event='start',arm=arm,seed=seed,uid=u,free=free,pid=child.pid)
  rc=child.wait()
  journal(Path('logs/chains.jsonl'),event='end',arm=arm,seed=seed,uid=u,rc=rc,pid=child.pid,elapsed=time.monotonic()-start)
  assert not rc and (p/'done.json').exists()
subprocess.run([sys.executable,'src/account.py',seed],check=True)
