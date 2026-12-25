from common import *
import contextlib,sqlite3,torch,numpy as np
from transformers import AutoTokenizer,AutoModel
from eval_citation import citation
class Retriever:
 def __init__(self,fuse=True):
  root=Path.cwd()
  sys.path[:0]=[str(root/'data/ragdeps'),str(root.parent/'rag_v5/src')]
  self.folder=Path('../quality_v1/indexes/qwen4')
  path=Path('../quality_v1/checkpoints/Qwen3-Embedding-4B')
  self.t=AutoTokenizer.from_pretrained(path,padding_side='left')
  self.m=AutoModel.from_pretrained(path,dtype=torch.bfloat16,device_map={'':0}).eval()
  db=sqlite3.connect('file:../rag_v4/data/clean.sqlite?mode=ro',uri=True)
  self.docs=list(db.execute('select id,name,body from texts where id>562522 order by id'))
  assert sha(js(self.docs))==read(self.folder/'config.json')['corpus']
  self.keys=[citation(cite(n)) for _,n,b in self.docs]
  self.v=np.concatenate([np.load(self.folder/f'{i}.npy') for i in range(0,len(self.docs),1024)]).astype('float32')
  self.ensemble=None
  if fuse:
   with contextlib.chdir(root.parent/'rag_v5'):
    from ensemble5 import Ensemble
    self.ensemble=Ensemble();self.ensemble.w=self.ensemble.w[:3]
    self.conf=read('configs/ensemble.json')
 def unique(self,order):
  seen=set();return [int(j) for j in order if self.keys[j] and self.keys[j] not in seen and not seen.add(self.keys[j])][:200]
 @torch.inference_mode()
 def query(self,qs):
  inp=['Instruct: Given a legal question, retrieve applicable Chinese statutes that directly answer the question\nQuery:'+q for q in qs]
  x=self.t(inp,padding=True,truncation=True,max_length=512,return_tensors='pt').to('cuda')
  vec=torch.nn.functional.normalize(self.m(**x,use_cache=False).last_hidden_state[:,-1].float()).half().cpu().numpy()
  dense=np.concatenate([vec.astype('float32')@self.v[i:i+1024].T for i in range(0,len(self.v),1024)],axis=1)
  if self.ensemble is not None:
   raw=np.concatenate([self.ensemble.scores([query]).cpu().numpy() for query in qs],axis=1)
   sims=self.ensemble.adjust(np.concatenate([raw,raw]),**self.conf)
  for i,q in enumerate(qs):
   qorder=np.argsort(-dense[i])[:250];order=self.unique(qorder)
   if self.ensemble is not None:
    v=sims[i];j=np.argpartition(-v,250)[:250]
    prior=self.unique(j[np.lexsort((j,-v[j]))])
    score=np.zeros(len(v))
    for r in [qorder[:200],prior]:score[r]+=1/(60+np.arange(1,len(r)+1))
    order=self.unique(np.argsort(-score)[:250])
   yield dict(query=sha(q),order=order,dense=[dict(chunk_id=str(self.docs[j][0]),name=self.docs[j][1],body=self.docs[j][2],version='snapshot') for j in self.unique(qorder)[:3]],best=[dict(chunk_id=str(self.docs[j][0]),name=self.docs[j][1],body=self.docs[j][2],version='snapshot') for j in order[:3]])
if __name__=='__main__':
 torch.cuda.set_per_process_memory_fraction(.20)
 r=Retriever()
 pool=[x for x in read('../rag_v5/data/audit/split.json') if x['split']=='val']
 expected=read('../quality_v1/indexes/qwen4/orders.json')
 records={}
 for i in range(0,len(pool),8):
  batch=pool[i:i+8]
  for x,e in zip(batch,r.query([x['question'] for x in batch]),strict=True):records[x['id']]=e
 save('indexes/live_val.json',records)
 print('top3 match',sum(e['order'][:3]==expected[uid]['rrf'][:3] for uid,e in records.items()),len(records))
