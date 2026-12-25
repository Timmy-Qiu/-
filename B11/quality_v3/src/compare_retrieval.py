from paired3 import *
from corpus3 import *
from collections import Counter
def run(pool,part):
 ix=read('indexes/D2.json');cfg=read('results/query_sweep.json')
 ds=docs();keys=[key(x['name']) for x in ds]
 methods={k:[{r['id']:ix[r['id']][k] for r in pool}] for k in ['dense','lex','rrf','single','mean','set','prior','retain','wide']}
 methods['query']=[read('indexes/query_'+str(s)+'/'+str(cfg['selected'])+'.json') for s in [7,42,2026]]
 out={};pairs={};hits={}
 gold={x['id']:targets(x) for x in pool}
 for method,orders in methods.items():
  scores=[];hits[method]={k:[] for k in [1,3,8]}
  for order in orders:
   z=np.array([[keys[j] in gold[x['id']] for j in order[x['id']][:100]] for x in pool])
   g=np.array([len(gold[x['id']]) for x in pool])
   s=dict(n=len(z),mrr10=float((z[:,:10]/np.arange(1,11)).max(1).mean()))
   for k in [1,3,8,30,100]:
    s['hit'+str(k)]=int(z[:,:k].any(1).sum())
    s['recall'+str(k)]=float((z[:,:k].sum(1)/g).mean())
    if k in hits[method]:hits[method][k].append({r['id']:int(v) for r,v in zip(pool,z[:,:k].any(1))})
   scores.append(s)
  out[method]=scores
 for k in [1,3,8]:
  for a,b in [('query','dense'),('query','set'),('set','single')]:
   pairs[f'{a}-{b}-{k}']=boot(pool,hits[a][k],hits[b][k])
 save(f'results/retrieval_{part}_complete.json',dict(scores=out,comparisons=pairs))
 print(part,pairs['query-dense-3'])
run(val(),'val');run(list(rows('data/D2.jsonl')),'oof')
