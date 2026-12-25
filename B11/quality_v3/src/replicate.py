"""Quality replication queue. Never submit dev/test jobs here."""
from common import *
import fcntl,subprocess,shutil
def train(gpu,scale,arm,seed,rank=8):
 tag=f'{scale}_{arm}_{seed}_r{rank}';p=Path('checkpoints')/tag
 if (p/'done.json').exists():return False
 if Path('logs/'+tag+'.failed').exists():return False
 with open('logs/task_'+tag+'.lock','a') as fd:
  try:fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
  except BlockingIOError:return False
  if (p/'done.json').exists():return False
  script='quality_ablate' if '-' in arm else 'quality_query' if arm.startswith('query') else 'quality'
  args=[f'src/{script}.py',scale,arm,str(seed)]+(['r16'] if rank==16 else [])
  journal(Path('logs/workers.jsonl'),event='submit',job=tag,gpu=gpu,args=args,kind='replicate')
  with open('logs/'+tag,'a') as out:
   rc=subprocess.call([sys.executable,'src/slot.py',gpu,'43000' if scale=='27B' else '23000',*args],stdout=out,stderr=subprocess.STDOUT,pass_fds=(fd.fileno(),))
  ok=not rc and (p/'done.json').exists()
  journal(Path('logs/workers.jsonl'),event='return',job=tag,gpu=gpu,code=rc,valid=ok)
  if not ok:save('logs/'+tag+'.failed',dict(utc=now(),code=rc))
  return True
def tasks():
 for seed in [42,2026]:
  for arm in ('querymix','queryplain','rotate','D2'):
   if not Path(f'checkpoints/4B_{arm}_7_r8/done.json').exists():continue
   yield ('4B',arm,seed,8)
 if not all(Path(f'checkpoints/4B_{arm}_{seed}_r8/done.json').exists() for arm in ['queryplain','querymix','full'] for seed in [7]):return
 candidates=[]
 for arm in ['queryplain','querymix','full']:
  d=Path('checkpoints')/('4B_'+arm+'_7_r8')
  best=read(d/'done.json')['best']['rag']
  m=read(d/f"q{best['q']}"/'summary.json')
  candidates.append((best['score'][0],best['score'][1],-m['rag']['outside'],-m['rag']['refuse'],arm))
 winner=max(candidates)[-1]
 if winner=='full':
  for seed in [42,2026]:yield ('4B','full',seed,8)
 else:
  for remove in ('nosafe','noset','noshuffle','noleco','noground','nogeneral','nohard'):
   if winner=='querymix' and remove=='nohard':continue
   yield ('4B',winner+'-'+remove,7,8)
 for seed in (7,42,2026):yield ('4B',winner,seed,16)
if __name__=='__main__':
 gpu=sys.argv[1]
 with open(f'logs/replicate{gpu}.lock','a') as lk:
  fcntl.flock(lk,fcntl.LOCK_EX|fcntl.LOCK_NB)
  while True:
   if shutil.disk_usage('.').free<15*2**30:time.sleep(60);continue
   if any(train(gpu,*args) for args in tasks()):continue
   if all(Path(f'checkpoints/4B_{arm}_7_r8/done.json').exists() for arm in ['queryplain','querymix','full']):break
   time.sleep(45)
