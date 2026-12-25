"""Dependent replication and removal jobs. Never imports a formal evaluator."""
from replicate import *
import statistics
SEEDS=(7,42,2026)
JOINT=('querymix','queryplain','full')
MORE='expanded ordered mean D1 half random_equal hard ordinary nosafe noground noleco nogeneral nohard noshuffle noset'.split()
def folder(scale,arm,seed,rank=8):
 return Path('checkpoints')/f'{scale}_{arm}_{seed}_r{rank}'
def done(*args):
 return (folder(*args)/'done.json').exists()
def score(scale,arm,rank=8,track='rag'):
 scores=[];ts=[];outside=0
 for seed in SEEDS:
  d=folder(scale,arm,seed,rank)
  w=read(d/'done.json')['best'][track]
  assert digest(d/(track+'.pt'))==w['sha256']
  p=d/('q'+str(w['q']))
  a=read(p/'summary.json')[track]
  assert w['score'][1]==a['strict'] and a['n']==54
  scores.append(w['score'][:2]);outside+=a['outside']
  ts.extend(x['seconds'] for x in rows(p/(track+'.jsonl')))
 hits=[x[1] for x in scores]
 return dict(arm=arm,rank=rank,passed=all(x[0] for x in scores),seeds=scores,mean=statistics.mean(hits),outside=outside,sd=statistics.stdev(hits),p95=sorted(ts)[int(.95*len(ts))])
def key(a):
 return (-int(a['passed']),-a['mean'],a['outside'],a['sd'],a['p95'],a['arm'],a['rank'])
def order(scale,arms):
 if not all(done(scale,a,s) for a in arms for s in SEEDS):return []
 scores=sorted([score(scale,a) for a in arms],key=key)
 path=Path(f'results/selection/{scale}_joint.json')
 with open('logs/wave-rank.lock','a') as lk:
  fcntl.flock(lk,fcntl.LOCK_EX)
  if path.exists():assert read(path)==scores
  else:save(path,scores)
 return [s['arm'] for s in scores]
def removals(arm):
 prefix='' if arm=='full' else arm+'-'
 for r in ['nosafe','noset','noshuffle','noleco','noground','nogeneral','nohard']:
  if arm=='querymix' and r=='nohard':continue
  yield prefix+r
def family(scale,arm):
 for seed in SEEDS:
  yield (scale,arm,seed,16)
  for r in removals(arm):yield (scale,r,seed,8)
def tasks():
 # Independent queues worker/replicate/confirm already handle the first screens.
 if done('4B','full',7):
  for s in SEEDS[1:]:yield ('4B','full',s,8)
 ranked=order('4B',JOINT)
 if ranked:
  if all(done('4B',a,s) for a in ('single','set') for s in SEEDS):
   for seed in SEEDS:
    for arm in ranked[:2]:yield ('27B',arm,seed,8)
   rt=order('27B',ranked[:2])
   if rt:yield from family('27B',rt[0])
  yield from family('4B',ranked[0])
 for s in SEEDS[1:]:
  for a in MORE:
   if done('4B',a,7):yield ('4B',a,s,8)
def complete():
 a=order('4B',JOINT)
 return bool(a and order('27B',a[:2]) and all(done('4B',z,7) for z in MORE) and all(done(*x) for x in tasks()))
if __name__=='__main__':
 gpu=sys.argv[1]
 with open(f'logs/wave{gpu}.lock','a') as lock:
  fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
  while True:
   if shutil.disk_usage('.').free<17*2**30:time.sleep(120);continue
   if any(train(gpu,*work) for work in tasks()):continue
   if complete():break
   time.sleep(120)
