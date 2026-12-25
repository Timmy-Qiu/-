from corpus3 import *
import numpy as np,torch
from transformers import AutoTokenizer,AutoModel
import torch.nn.functional as F
folder=root/'quality_v1/indexes/qwen4'
modelpath=root/'quality_v1/checkpoints/Qwen3-Embedding-4B'
def path(q):return Path('indexes/queries')/(sha(q)+'.npy')
def load_vectors():
 a=np.concatenate([np.load(folder/f'{i}.npy') for i in range(0,len(docs()),1024)])
 assert len(a)==len(docs())
 return a
class Encoder:
 def __init__(self):
  self.t=AutoTokenizer.from_pretrained(modelpath,padding_side='left',local_files_only=True)
  self.m=AutoModel.from_pretrained(modelpath,dtype=torch.bfloat16,device_map={'':0},local_files_only=True).eval()
 @torch.inference_mode()
 def encode(self,qs):
  inp=['Instruct: Given a legal question, retrieve applicable Chinese statutes that directly answer the question\nQuery:'+q for q in qs]
  x=self.t(inp,padding=True,truncation=True,max_length=512,return_tensors='pt').to('cuda')
  return F.normalize(self.m(**x,use_cache=False).last_hidden_state[:,-1].float()).half().cpu().numpy()
if __name__=='__main__':
 Path('indexes/queries').mkdir(exist_ok=True)
 query=[x['question'] for x in list(rows('data/D2.jsonl'))+val()]
 if len(sys.argv)>1:query=[x['question'] for x in rows(sys.argv[1])]
 query=[q for q in dict.fromkeys(query) if not path(q).exists()]
 if not query:sys.exit()
 torch.cuda.set_per_process_memory_fraction(.17)
 enc=Encoder()
 start=time.monotonic()
 for i in range(0,len(query),8):
  batch=query[i:i+8]
  vectors=enc.encode(batch)
  for q,v in zip(batch,vectors,strict=True):
   assert abs(np.linalg.norm(v)-1)<.005
   dest=path(q);tmp=dest.with_suffix('.tmp.npy')
   np.save(tmp,v);tmp.replace(dest)
  if i%80==0:print(i,len(query),time.monotonic()-start)
 print('completed',len(query),torch.cuda.max_memory_allocated())
