from system3 import *
from core3 import init,restore,stamp
from paired3 import boot
def report(rr,pool):
 stats=metrics(rr,pool)
 stats['guarded']=metrics([x|dict(prediction=x['system']) for x in rr],pool)
 stats['calls']=sum(r['calls'] for r in rr)
 stats['tokens']=sum(r['total_tokens'] for r in rr)
 stats['seconds']=sum(r['generation_s'] for r in rr)
 stats['p95']=float(np.quantile([r['generation_s'] for r in rr],.95))
 stats['invalid']=sum(not x['prediction'] for x in rr)
 stats['multihit']=sum(citation(r['prediction']) in targets(x) for r,x in zip(rr,pool) if len(targets(x))>1)
 stats['first_choice']=sum(r['raw']=='1' for r in rr)
 return stats
def evidence(pool):
 orig=read('indexes/D2.json')
 r=[orig[x['id']] for x in pool]
 legacy=read(root/'quality_v1/indexes/qwen4/orders.json')
 for x,z in zip(pool,r):z.update(legacy=legacy[x['id']]['rrf'])
 import adapt
 from embed import path,load_vectors
 mat=load_vectors().astype('f');X=np.stack([np.load(path(x['question'])) for x in pool]).astype('f')
 for seed in [7,42,2026]:
  o=adapt.order(seed);cal=read(adapt.folder(seed)/'cal.json')
  for x,z,v in zip(pool,r,adapt.project(X,seed),strict=True):
   top=o[x['id']];conf=adapt.feats(top,mat[top]@v,z)
   z['query'+str(seed)]=top
   z['prob'+str(seed)]=confidence(dict(confidence=conf),cal)
 return r
def load_model(scale,weight,rank=8):
 if str(weight)=='base':return setup(scale)
 if rank==8:return setup(scale,weight)
 t,m,p,opt=init(scale,7,rank);restore(weight,p);m.requires_grad_(False);m.eval()
 return t,m
def run(scale,tag,weight,rank,seed,mode,extent):
 t,m=load_model(scale,weight,rank)
 dest=Path('results/diagnostic')/tag;dest.mkdir(parents=True,exist_ok=True)
 p=val();r=evidence(p);q='query'+str(seed)
 plans=[(method,'3',mode,4,0) for method in ['dense','set',q,'legacy']]
 if extent=='all':
  plans+=[(method,'3',mode,4,0) for method in ['lex','rrf','single','mean','wide','prior','retain']]
  plans+=[(q,k,mode,4,0) for k in ['0','1','8','retry','equal8']]
  plans+=[(q,'3',dec,4,0) for dec in ['free','number','prob'] if dec!=mode]
  plans+=[(q,'3',mode,b,j) for b,j in [(1,0),(8,0),(4,1),(4,2)]]
 stats={};all_={}
 for method,k,dec,b,j in plans:
  name='_'.join(map(str,[method,k,dec,b,j]));f=dest/(name+'.jsonl')
  if not f.exists():
   if k=='equal8':
    out=matched_control(t,m,p,r,all_[(method,'retry',dec,b,j)],method,dec,b)
   else:out=engine(t,m,p,r,method,k,dec,b,j,True)
   lines(f,out)
  out=list(rows(f));all_[(method,k,dec,b,j)]=out
  a=report(out,p)
  if j or b!=4:
   ref=all_[method,k,dec,4,0]
   a['flips']=sum(citation(x['prediction'])!=citation(y['prediction']) for x,y in zip(out,ref))
  stats[name]=a;print(name,a['strict'],a['guarded']['strict'],a['covered'],round(a['seconds'],1))
 save(dest/'done.json',dict(stats=stats,weight=digest(weight) if str(weight)!='base' else 'base',scale=scale,rank=rank,peak=torch.cuda.max_memory_allocated()))
if __name__=='__main__':
 scale,tag,path,rank,seed,mode,extent=sys.argv[1:]
 run(scale,tag,path,int(rank),int(seed),mode,extent)
