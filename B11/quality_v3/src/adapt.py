"""Query-only residual on frozen embedding, fitted on training folds."""
from corpus3 import *
from rank3 import calibrate,confidence
from query_adapter import apply
import numpy as np
def folder(seed):return Path('indexes')/('query_'+str(seed))
def chosen():return read('results/query_sweep.json')['selected']
def order(seed):return read(folder(seed)/f'{chosen()}.json')
def project(X,seed,fold=-1):
 p=np.load(folder(seed)/f'{fold}.npz')
 return apply(X,p['A']*chosen(),p['B'])
def feats(top,scores,orig):
 return [float(scores[0]),float(scores[0]-scores[1]),float(scores[0]-scores[3]),float(top[0]==orig['dense'][0]),float(top[0] in orig['lex'][:10]),float(len(set(top[:3])&set(orig['set'][:3]))),orig['prob']]
def live_query(batch,vec,idx,ranks,seed):
 selected=np.flatnonzero(idx[4]);cal=read(folder(seed)/'cal.json')
 vals=project(vec.astype('f'),seed)@idx[2][selected].T
 for r,z in zip(ranks,vals,strict=True):
  j=np.argpartition(-z,100)[:100];ix=j[np.lexsort((j,-z[j]))]
  top=selected[ix].tolist()
  conf=feats(top,z[ix],r)
  r['query'+str(seed)]=top
  r['prob'+str(seed)]=confidence(dict(confidence=conf),cal)
if __name__=='__main__':
 from embed import path,load_vectors
 mat=load_vectors().astype('f')
 keys=[key(d['name']) for d in docs()]
 orig=read('indexes/D2.json')
 train=list(rows('data/D2.jsonl'))
 for seed in [7,42,2026]:
  out=order(seed);features=[];y=[]
  for fold in range(5):
   batch=[r for r in train if r['fold']==fold]
   vectors=project(np.stack([np.load(path(x['question'])) for x in batch]).astype('f'),seed,fold)
   for r,vec in zip(batch,vectors,strict=True):
    u=r['id'];top=out[u]
    features.append(feats(top,mat[top]@vec,orig[u]))
    y.append(bool({keys[j] for j in top[:3]}&targets(r)))
  cal=calibrate(features,y)
  prob=np.array([confidence(dict(confidence=v),cal) for v in features])
  curve=[dict(p=float(t),reject=int((prob<t).sum()),missed=int(((prob<t)&y).sum()),accepted_error=int(((prob>=t)&~np.array(y)).sum())) for t in sorted(prob)]
  cal.update(abstain=max(x['p'] for x in curve if x['reject']<=.02*len(y)),retry=float(np.quantile(prob,.4)))
  save(folder(seed)/'cal.json',cal);save(folder(seed)/'curve.json',curve)
  print(seed,cal['abstain'],cal['retry'])
