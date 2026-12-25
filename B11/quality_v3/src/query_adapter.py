from embed import path,load_vectors
from rank3 import summarize
from corpus3 import *
import numpy as np,torch,random
import torch.nn.functional as F
def fit(X,D,Y,index,seed):
 torch.manual_seed(seed);rng=random.Random(seed)
 width=X.shape[-1]
 A=torch.nn.Parameter(torch.randn(width,8)/width**.5);B=torch.nn.Parameter(torch.zeros(8,width))
 opt=torch.optim.AdamW([A,B],lr=.001)
 order=list(index);history=[]
 for epoch in range(3):
  rng.shuffle(order);running=[]
  for j in range(0,len(order),32):
   ix=order[j:j+32];q=X[ix]
   v=F.normalize(q+q@A@B);mask=Y[ix]
   score=torch.bmm(D[ix],v[:,:,None]).squeeze(-1)*40
   z=score+torch.where(mask,0.,np.log(.3))
   objective=(torch.logsumexp(z,1)-torch.logsumexp(z.masked_fill(~mask,-torch.inf),1)).mean()
   opt.zero_grad();objective.backward();opt.step()
   running.append(objective.item())
  history.append(float(np.mean(running)))
 return A.detach().numpy(),B.detach().numpy(),history
def apply(X,A,B):
 q=X+X@A@B
 return q/np.linalg.norm(q,axis=-1,keepdims=True)
if __name__=='__main__':
 start=time.monotonic()
 pool=list(rows('data/D2.jsonl'));N=len(pool);all_=pool+val()
 docs_=docs();keys=[key(d['name']) for d in docs_]
 loc={keys[j]:j for j,d in enumerate(docs_) if matches(d)}
 allowed=np.array(sorted(loc.values()))
 raw=read('indexes/D2.json')
 mat=load_vectors().astype('f');X=np.stack([np.load(path(x['question'])) for x in all_]).astype('f')
 candidates=[];y=[]
 for x in pool:
  g={loc[key(k['name'])] for k in x['gold_keys']};assert len(g)<=64
  a=list(dict.fromkeys(sorted(g)+raw[x['id']]['dense']))[:64]
  candidates.append(a);y.append([j in g for j in a])
 D=torch.from_numpy(mat[candidates]);Y=torch.tensor(y)
 result={};meta=[]
 for fold in [0,1,2,3,4,-1]:
  train=[i for i in range(N) if pool[i]['fold']!=fold]
  pred=[i for i in range(N) if pool[i]['fold']==fold] if fold>=0 else list(range(N,len(all_)))
  assert not set(train)&set(pred)
  A,B,history=fit(torch.from_numpy(X),D,Y,train,7)
  np.savez('indexes/query'+str(fold)+'.npz',A=A,B=B)
  scores=apply(X[pred],A,B)@mat[allowed].T
  for i,z in zip(pred,scores):
   j=np.argpartition(-z,100)[:100]
   result[all_[i]['id']]=allowed[j[np.lexsort((j,-z[j]))]].tolist()
  print(fold,history,time.monotonic()-start)
  meta.append(dict(fold=fold,train=[pool[j]['id'] for j in train],loss=history))
 def stats(rows_):
  y=np.array([[keys[j] in targets(x) for j in result[x['id']]] for x in rows_])
  return dict(n=len(y),r100=float((y.sum(1)/[len(targets(x)) for x in rows_]).mean()),**{'h'+str(k):int(y[:,:k].any(1).sum()) for k in [1,3,8,100]})
 save('indexes/query.json',result)
 save('results/query.json',dict(oof=stats(pool),val=stats(val()),elapsed=time.monotonic()-start,folds=meta))
 print(stats(pool),stats(val()))
