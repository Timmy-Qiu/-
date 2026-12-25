from corpus3 import *
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from scipy.sparse import save_npz,load_npz
from joblib import dump,load
I=Path('indexes')
def lexical():
 path=I/'lex.joblib'
 if path.exists():return load(path),load_npz(I/'lex.npz')
 vec=TfidfVectorizer(analyzer='char',ngram_range=(1,3),min_df=3,sublinear_tf=True,dtype=np.float32)
 M=vec.fit_transform([norm(d['name']+d['body']) for d in docs()])
 save_npz(I/'lex.npz',M);dump(vec,path)
 return vec,M
def index():
 from embed import load_vectors
 vec,X=lexical()
 a=load_vectors().astype('f')
 keys=[key(d['name']) for d in docs()]
 ok=np.array([matches(d) for d in docs()])
 print('verified',ok.sum(),len(set(k for k,b in zip(keys,ok) if b)))
 return vec,X,a,keys,ok
def retrieve(idx,qs,vs):
 vec,X,a,keys,ok=idx
 dense=vs.astype('f')@a.T
 sp=(vec.transform([norm(q) for q in qs])@X.T).toarray()
 def unique(s,n=200):
  sel=np.argpartition(-s,1500)[:1500];seen=set();res=[]
  for j in sel[np.lexsort((sel,-s[sel]))]:
   k=keys[j]
   if ok[j] and k not in seen:seen.add(k);res.append(int(j))
   if len(res)>=n:break
  assert len(res)==n
  return res
 for d,l in zip(dense,sp):
  denseids,lexids=unique(d),unique(l)
  rrf=np.zeros_like(d)
  for ids_ in (denseids,lexids):rrf[ids_]+=1/(61+np.arange(len(ids_)))
  order=unique(rrf,100)
  cols=np.stack([d[order],l[order],rrf[order]*60,*[np.array([60/(61+o.index(j)) if j in o else 0 for j in order]) for o in [denseids,lexids]]],1)
  yield dict(dense=denseids[:100],lex=lexids[:100],rrf=order,features=cols.round(6).tolist())
if __name__=='__main__':
 from embed import path
 idx=index()
 pool=list(rows('data/D2.jsonl'))+val();out={}
 for i in range(0,len(pool),32):
  batch=pool[i:i+32];qs=[x['question'] for x in batch]
  for x,r in zip(batch,retrieve(idx,qs,np.stack([np.load(path(q)) for q in qs])),strict=True):out[x['id']]=r
  print(i,flush=True)
 save(I/'strict.json',js(out))
