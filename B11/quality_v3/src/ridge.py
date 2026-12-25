"""Closed-form query regression to unit-length gold-centroid directions, no decoder labels."""
from corpus3 import *
from embed import load_vectors,path
import numpy as np
from scipy.linalg import solve
def unit(x):return x/np.maximum(1.e-7,np.linalg.norm(x,axis=-1,keepdims=True))
def train(x,y,reg):
 # Remove the generic legal language component and predict the centered residual.
 xc=x.mean(0);dc=(y-x).mean(0);z=x-xc
 a=solve(z@z.T+np.eye(len(z),dtype='f')*reg,(y-x)-dc,assume_a='pos')
 return xc,z,a,dc
def delta(q,model):
 xc,z,a,dc=model
 return (q-xc)@z.T@a+dc
def metric(data,orders,keys):
 h=np.array([[keys[j] in targets(x) for j in orders[x['id']]] for x in data])
 return dict(n=len(data),h1=int(h[:,0].sum()),h3=int(h[:,:3].any(1).sum()),h8=int(h[:,:8].any(1).sum()),r100=float(np.mean(h.sum(1)/[len(targets(x)) for x in data])))
def top(i,z):
 j=np.argpartition(-z,100)[:100]
 return i[j[np.lexsort((j,-z[j]))]].tolist()
if __name__=='__main__':
 start=time.monotonic()
 pool=list(rows('data/D2.jsonl'));ds=docs()
 keys=[key(d['name']) for d in ds]
 loc={keys[j]:j for j,d in enumerate(ds) if matches(d)}
 allowed=np.array(sorted(loc.values()));mat=load_vectors().astype('f')
 m=mat[allowed].T.copy()
 X=np.stack([np.load(path(x['question'])) for x in pool]).astype('f')
 Y=unit(np.stack([mat[[loc[key(g['name'])] for g in r['gold_keys']]].mean(0) for r in pool]))
 base=X@m
 sweeps=[];orders={}
 for reg in [.1,1.]:
  diff=np.zeros_like(X)
  for fold in range(5):
   test=np.array([x['fold']==fold for x in pool])
   diff[test]=delta(X[test],train(X[~test],Y[~test],reg))
  scores=diff@m
  for weight in [.25,.5,1.]:
   o={x['id']:top(allowed,z) for x,z in zip(pool,base+weight*scores,strict=True)}
   result=dict(reg=reg,weight=weight,**metric(pool,o,keys));print(result)
   orders[reg,weight]=o;sweeps.append(result)
 sweep=read('results/query_sweep.json')
 ref={m:np.mean([s[str(sweep['selected'])][m] for s in sweep['oof'].values()]) for m in ['h1','h3']}
 eligible=[x for x in sweeps if x['h3']>=ref['h3'] and x['h1']>ref['h1']]
 best=max(eligible or sweeps,key=lambda s:(s['h1'],s['h3'],s['r100'],-s['weight']))
 model=train(X,Y,best['reg'])
 np.savez('indexes/ridge.npz',*model)
 validation=val()
 q=np.stack([np.load(path(x['question'])) for x in validation]).astype('f')
 out={r['id']:top(allowed,z) for r,z in zip(validation,(q+best['weight']*delta(q,model))@m,strict=True)}
 save('indexes/ridge.json',js(orders[best['reg'],best['weight']]|out))
 summary=dict(criteria=ref,sweep=sweeps,selected=best,eligible=bool(eligible),val=metric(validation,out,keys),wall_s=time.monotonic()-start)
 save('results/ridge.json',summary)
 print(summary['eligible'],summary['val'])
