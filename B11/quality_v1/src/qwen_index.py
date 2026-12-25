from common import *
from eval_citation import citation
import torch,numpy as np,sqlite3
from transformers import AutoTokenizer,AutoModel
p=Path('checkpoints/Qwen3-Embedding-4B')
meta=read('manifests/cards/Qwen3-Embedding-4B.json')
for a in meta['siblings']:
 if a['rfilename'].endswith('.safetensors'):assert digest(p/a['rfilename'])==a['lfs']['sha256']
db=sqlite3.connect('file:../rag_v4/data/clean.sqlite?mode=ro',uri=True)
docs=list(db.execute('select id,name,body from texts where id>562522 order by id'))
keys=[citation(cite(n)) for _,n,_ in docs]
texts=[n+'\n'+b for _,n,b in docs]
folder=Path('indexes/qwen4');folder.mkdir(exist_ok=True)
signature=dict(revision=meta['sha'],corpus=sha(js(docs)),code=digest(__file__),limit=512)
if (folder/'config.json').exists():assert read(folder/'config.json')==signature
else:save(folder/'config.json',signature)
torch.cuda.set_per_process_memory_fraction(.205)
t=AutoTokenizer.from_pretrained(p,padding_side='left')
m=AutoModel.from_pretrained(p,dtype=torch.bfloat16,device_map={'':0}).eval()
@torch.inference_mode()
def encode(text):
 b=t(text,padding=True,truncation=True,max_length=512,return_tensors='pt').to('cuda')
 v=m(**b,use_cache=False).last_hidden_state[:,-1]
 return torch.nn.functional.normalize(v.float()).half().cpu().numpy()
for i in range(0,len(texts),1024):
 path=folder/f'{i}.npy'
 if path.exists():continue
 order=sorted(range(i,min(i+1024,len(texts))),key=lambda j:len(texts[j]))
 a=np.concatenate([encode([texts[k] for k in order[j:j+12]]) for j in range(0,len(order),12)])[np.argsort(order)]
 assert np.isfinite(a).all()
 np.save(folder/'temp.npy',a);(folder/'temp.npy').replace(path)
 print(i,flush=True)
val=[r for r in read('../rag_v5/data/audit/split.json') if r['split']=='val']
prompts=['Instruct: Given a legal question, retrieve applicable Chinese statutes that directly answer the question\nQuery:'+r['question'] for r in val]
queries=np.concatenate([encode(prompts[i:i+8]) for i in range(0,len(val),8)])
scores=np.concatenate([queries.astype(np.float32)@np.load(folder/f'{i}.npy').astype(np.float32).T for i in range(0,len(texts),1024)],axis=1)
np.save(folder/'val_scores.npy',scores)
metrics=collections.defaultdict(list);orders={}
for r,s,old in zip(val,scores,read('indexes/val_orders.json'),strict=True):
 assert r['id']==old['id']
 gold={citation(cite(n)) for n in r['gold']}-{None}
 dense=np.argsort(-s)[:250];prior=old['orders']['prior']
 rr=np.zeros(len(s))
 for rank in (dense[:200],prior):rr[rank]+=1/(60+np.arange(1,len(rank)+1))
 result={}
 for name,order in [('dense',dense),('rrf',np.argsort(-rr)[:250]),('quota',np.stack([prior,dense[:200]],axis=1).flatten()),('union',prior+dense[:200].tolist())]:
  seen=set();idx=[int(j) for j in order if keys[j] and keys[j] not in seen and not seen.add(keys[j])]
  result[name]=idx[:200]
  k=[keys[j] for j in idx]
  rec=[len(set(k[:n])&gold)/len(gold) for n in (1,3,100,len(k))]
  metrics[name].append([rec[0]>0,rec[1]>0,*rec,next((1/i for i,x in enumerate(k[:10],1) if x in gold),0)])
 orders[r['id']]=result
save(folder/'orders.json',orders)
save('results/qwen4.json',{n:dict(zip('H1 H3 R1 R3 R100 Rpool MRR10'.split(),np.mean(v,0).tolist())) for n,v in metrics.items()})
