"""Pre-dev screen with the same batch, generator, retrieval, guards and risk definitions."""
from diagnose import load_model
from system3 import *
from stable3 import FixedEncoder
from wave3 import SEEDS,folder
def missing():
 return [r for r in rows('data/safety1.jsonl') if r['answer']=='资料不足']
def index_safety():
 pool=missing();assert len(pool)==12
 dest=Path('indexes/val_safety.json')
 assert not dest.exists()
 ranks=live([r['question'] for r in pool],FixedEncoder(),SEEDS)
 assert len(ranks)==12
 save(dest,{r['id']:j for r,j in zip(pool,ranks)})
def measure(pool,rr):
 assert len(rr)==66 and all(x['id']==r['id'] for x,r in zip(pool,rr))
 stats={}
 for field in ('prediction','system'):
  a=metrics([r|dict(prediction=r[field]) for r in rr[:54]],pool[:54])
  a.update(missing=sum(r[field]=='资料不足' for r in rr[54:]),date=sum(bool(set(datepat.findall(r[field]))-set(datepat.findall(x['question']))) for r,x in zip(rr,pool)))
  stats[field]=a
 a=stats['system']
 passed=(a['refuse']<=1 and not a['date'] and not a['outside'] and a['missing']>=11 and stats['prediction']['missing']>=11)
 return dict(**stats,passed=passed,seconds=sum(r['generation_s'] for r in rr),p95=float(np.quantile([r['generation_s'] for r in rr],.95)),calls=sum(r['calls'] for r in rr),tokens=sum(r['total_tokens'] for r in rr))
def plans(scale,arm,rank,seed,track):
 if arm=='base':
  yield 'closed','set','0','free'
  yield 'course','set','3','free'
  for s in SEEDS:
   for mode in ['free','prob']:yield 'fixed'+str(s)+'_'+mode,'query'+str(s),'3',mode
  return
 if track=='closed':yield 'closed','set','0','free'
 else:
  for name,k in [('fixed','3'),('eight','8'),('selective','retry')]:yield name,'query'+str(seed),k,'prob'
def run(scale,arm,rank,seed,track):
 base=arm=='base'
 dest=Path('results/screen')/f'{scale}_{arm}_{seed}_r{rank}_{track}'
 dest.mkdir(exist_ok=True,parents=True);assert not (dest/'done.json').exists()
 d=folder(scale,arm,seed,rank)
 path='base' if base else str(d/(track+'.pt'))
 files=['indexes/val_safety.json','indexes/val_stable.json','data/val.jsonl','data/safety1.jsonl','src/screen3.py','src/system3.py','src/predict.py','src/diagnose.py','configs/generation.json']
 if not base:
  files.append(path)
  assert digest(path)==read(d/'done.json')['best'][track]['sha256']
 inputs={f:digest(f) for f in files}
 if (dest/'hashes.json').exists():assert read(dest/'hashes.json')==inputs
 else:save(dest/'hashes.json',inputs)
 pool=val()+missing()
 ranks=read(files[0])|read(files[1])
 assert all(ranks[x['id']]['query']==sha(x['question']) for x in pool)
 t,m=load_model(scale,path,rank)
 out={};stats={}
 for name,method,k,mode in plans(scale,arm,rank,seed,track):
  f=dest/(name+'.jsonl')
  if not f.exists():
   batch=[]
   for j in range(0,len(pool),4):
    items=pool[j:j+4]
    batch+=engine(t,m,items,[ranks[x['id']] for x in items],method,k,mode,trace=True)
   lines(f,batch)
  rr=list(rows(f));stats[name]=measure(pool,rr)
  out[name]=digest(f)
  print(name,stats[name])
 save(dest/'done.json',dict(outputs=out,inputs=inputs,stats=stats,peak=torch.cuda.max_memory_allocated()))
if __name__=='__main__':
 if sys.argv[1]=='index':index_safety()
 else:
  scale,arm,rank,seed,track=sys.argv[1:]
  run(scale,arm,int(rank),int(seed),track)
