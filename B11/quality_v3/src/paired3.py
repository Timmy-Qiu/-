"""Stratified paired question-cluster bootstrap. Replicates are not new cases."""
from corpus3 import *
import numpy as np
def boot(gold,a,b,seed=7,draws=10000):
 # a,b: one uid->0/1 dictionary per training seed, ordered 7,42,2026.
 ids_=[r['id'] for r in gold]
 assert all(x.keys()==set(ids_) for x in a+b) and len(set(ids_))==len(ids_)
 assert len(a)==len(b) or min(len(a),len(b))==1
 A,B=[np.array([[r[u] for u in ids_] for r in group],float) for group in (a,b)]
 delta=(A-B).mean(0)
 groups=collections.defaultdict(list);strata=collections.defaultdict(list)
 for i,r in enumerate(gold):groups[r['group_id']].append(i)
 for u,j in sorted(groups.items()):strata[min(3,max(len(targets(gold[i])) for i in j))].append(j)
 rng=np.random.default_rng(seed);num=np.zeros(draws);den=np.zeros(draws)
 for k,values in sorted(strata.items()):
  s=np.array([delta[j].sum() for j in values]);n=np.array(list(map(len,values)))
  indices=rng.integers(len(s),size=(draws,len(s)))
  num+=s[indices].sum(1);den+=n[indices].sum(1)
 diff=num/den*100
 def stats(X):
  scores=X.mean(1)*100
  return dict(counts=X.sum(1).astype(int).tolist(),mean=scores.mean(),sd=scores.std(ddof=1) if len(X)>1 else None)
 return dict(n=len(gold),groups=len(groups),strata={str(k):len(v) for k,v in strata.items()},a=stats(A),b=stats(B),delta_pp=delta.mean()*100,ci95=np.quantile(diff,[.025,.975]).tolist(),ci975=np.quantile(diff,[.0125,.9875]).tolist(),gains=(A>B).sum(1).tolist(),losses=(A<B).sum(1).tolist(),net_questions=int((delta>0).sum()-(delta<0).sum()),seed=seed,draws=draws)
def hits(path,gold):
 g={x['id']:targets(x) for x in gold}
 records=[x for x in rows(path) if x['id'] in g]
 assert len(records)==len(g)
 return {r['id']:int(citation(r['prediction']) in g[r['id']]) for r in records}
if __name__=='__main__':
 v=val()
 hist={}
 for d in sorted(Path('results/baselines').iterdir()):
  data={p.stem:[hits(p,v)] for p in d.glob('*.jsonl')}
  hist[d.name]={k:boot(v,x,data['upgraded']) for k,x in data.items() if k!='upgraded'}
 save('results/paired_history_val.json',hist)
 for k in ['27B_direct','4B_contrast']:
  print(k,'eight vs top3',hist[k]['eight'])
