from corpus3 import *
import zipfile,torch,numpy as np
from transformers import AutoModel,AutoTokenizer
from datasketch import MinHash
meta=read('cache/csaid-files')['Data']['Files']
for x in meta:
 if x['Name'].endswith('.json'):assert digest('cache/csaid-'+x['Name'])==x['Sha256']
with zipfile.ZipFile(root/'test1/data/stard/release.zip') as z:
 known=[norm(x['问题']) for x in json.loads(z.read('STARD-main/data/queries.json'))]
db=read('cache/csaid-corpus.json')
pool=list(read('cache/csaid-eval.json').values())
assert len(db)==79055 and len(pool)==118
lookup=collections.defaultdict(list)
for i,b in enumerate(db):lookup[b].append(i)
ts=[norm(x['query']) for x in pool]+known
p=root/'test1/models/bge-small-zh-v1.5'
t=AutoTokenizer.from_pretrained(p)
m=AutoModel.from_pretrained(p).eval()
with torch.inference_mode():
 def embed(s):
  x=t(s,padding=True,truncation=True,max_length=512,return_tensors='pt')
  return torch.nn.functional.normalize(m(**x).last_hidden_state[:,0].float()).numpy()
 vec=np.concatenate([embed(ts[i:i+32]) for i in range(0,len(ts),32)])
def signature(t):
 h=MinHash(seed=7,num_perm=128)
 h.update_batch([t[j:j+3].encode() for j in range(max(len(t)-2,1))])
 return h.hashvalues
sigs=np.stack(list(map(signature,ts)))
q=[];labels=[];audit=collections.Counter()
for i,r in enumerate(pool):
 uid='csaid-'+sha(ts[i])[:16]
 gold=[lookup[x] for x in set(r['Final_label'])]
 refs_idx=list(range(118,len(ts)))+list(range(i))
 if not valid(r['query']):reason='privacy'
 elif ts[i] in known or ts[i] in ts[:i]:reason='exact'
 elif (sigs[refs_idx]==sigs[i]).mean(axis=1).max()>=.3828125:reason='minhash'
 elif (vec[refs_idx]@vec[i]).max()>=.89054:reason='semantic'
 elif not gold or not all(gold):reason='unmapped'
 else:reason='eligible'
 audit[reason]+=1
 q.append(dict(id=uid,question=redact(r['query']),status=reason))
 labels.append(dict(id=uid,positive_groups=gold))
lines('data/csaid.inputs.jsonl',q)
lines('data/csaid.labels.jsonl',labels)
save('manifests/csaid.json',dict(revision=meta[-1]['Revision'],use='local research only, mixed real, constructed and retrieval failures',source='https://arxiv.org/abs/2601.17692',audit=dict(audit),hashes={f:digest(f) for f in ['cache/csaid-corpus.json','cache/csaid-eval.json','data/csaid.inputs.jsonl','data/csaid.labels.jsonl']}))
print(audit)
