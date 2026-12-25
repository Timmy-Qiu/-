from corpus3 import *
import numpy as np,torch,zipfile,random
from datasketch import MinHash
from transformers import AutoModel,AutoTokenizer
from collections import Counter,defaultdict
cfg=read('configs/protocol.json')
with zipfile.ZipFile(root/'test1/data/stard/release.zip') as z:
 base='STARD-main/data/'
 split={s:{'stard-'+l.split(b'\t')[0].decode() for l in z.read(base+'example/'+s+'.query.txt').splitlines()} for s in ['train','dev']}
 queries={'stard-'+str(x['query_id']):x for x in json.loads(z.read(base+'queries.json'))}
 articles={x['id']:x['name'] for x in map(json.loads,z.open(base+'corpus.jsonl'))}
 save('manifests/STARD_LICENSE',z.read('STARD-main/LICENSE').decode())
assert not split['train']&split['dev']
tune={'stard-'+str(i) for i in read(root/'test1/results/hybrid_selection.json')['train_ids']}
orig={r['id']:r for r in rows(Q/'data/direct.jsonl')}
old_eval={'stard-'+str(i) for i in read(root/'test1/results/rerank/selection.json')['holdout_ids']}
past=set(tune)
for p in (root/'test1/data').glob('*_sft/train.jsonl'):
 past.update('stard-'+str(x['id']) for x in rows(p) if 'STARD' in x.get('source','').upper())
prompts={norm(x[0].split('\n')[0]) for x in read(root/'test1/data/b11/sft.json')}
past|={i for i,x in queries.items() if norm(x['问题']) in prompts and i in split['train']}
folds=read(root/'rag_v5/data/audit/split.json')
v=[r for r in folds if r['split']=='val']
assert len(v)==54
lines('data/val.jsonl',v)
held={r['id'] for r in folds if r['split']!='train'}|{x['id'] for x in rows(D/'core.jsonl') if x['source']=='stard'}|old_eval|split['dev']
ban=set(read(Q/'manifests/isolation.json')['ban'])
assert len(past)==479 and len(orig)==452
assert orig.keys().isdisjoint(past)
ids_all=sorted(queries)
texts=[norm(queries[k]['问题']) for k in ids_all]
index={k:j for j,k in enumerate(ids_all)}
assert len(ids_all)==1543
def minhash(t):
 m=MinHash(num_perm=128,seed=7)
 m.update_batch([t[k:k+3].encode() for k in range(max(1,len(t)-2))])
 return m.hashvalues
mhs=np.array([minhash(t) for t in texts])
path=root/'test1/models/bge-small-zh-v1.5'
t=AutoTokenizer.from_pretrained(path,local_files_only=True)
m=AutoModel.from_pretrained(path,local_files_only=True).eval()
with torch.inference_mode():
 arr=[]
 for j in range(0,len(texts),32):
  x=t(texts[j:j+32],padding=True,truncation=True,max_length=512,return_tensors='pt')
  arr.append(torch.nn.functional.normalize(m(**x).last_hidden_state[:,0].float()).numpy())
 vec=np.concatenate(arr)
sim=vec@vec.T
hs=[index[k] for k in sorted(held)]
train=[];taken=[];record=[];counts=Counter()
for i in sorted(orig)+sorted(past):
 j=index[i];x=queries[i];q=x['问题'].strip();text=norm(q)
 group='D1' if i in orig else 'extra'
 reason='keep'
 keys=sorted({articles[idx] for idx in x['match_id']})
 eligible=[a for a in keys if key(a) in laws()]
 if i not in split['train'] or i in held:reason='protected'
 elif i in ban:reason='old_ban'
 elif not text or not valid(q):reason='pii_or_empty'
 elif not eligible:reason='missing_law'
 else:
  ref=hs+taken
  jac=(mhs[ref]==mhs[j]).mean(axis=1)
  if text in {texts[k] for k in ref}:reason='exact'
  elif jac.max()>=cfg['minhash']:reason='minhash'
  elif sim[j,ref].max()>=cfg['cosine']:reason='semantic'
 record.append(dict(id=i,source=group,reason=reason,question_hash=sha(text),max_held_cosine=float(sim[j,hs].max())))
 counts[group+'/'+reason]+=1
 if reason!='keep':continue
 taken.append(j)
 if i in orig:
  assert norm(orig[i]['question'])==text and targets(orig[i])=={key(a) for a in keys}-{None}
  a=orig[i]['answer']
 else:a=cite(eligible[0])
 assert citation(a) in laws()
 k=sha(text)
 label=[dict(name=cite(n),law_id=d['id'],version=d['version'],article=d['article'],body_hash=sha(d['text']),span=[d['start'],d['end']]) for n in eligible for d in [laws()[key(n)]]]
 train.append(dict(id=i,parent_id=i,group_id=k,fold=int(k,16)%5,question=q,question_hash=k,raw_sha=sha(js(x)),gold=keys,gold_keys=label,answer=a,source='STARD',license='MIT',pool=group,reviewed=False,label_type='source'))
assert len(set(r['group_id'] for r in train))==len(train)
assert not held&{r['id'] for r in train}
lines('manifests/isolation.jsonl',record)
d1=[r for r in train if r['pool']=='D1']
extra=sorted([r for r in train if r['pool']=='extra'],key=lambda r:sha('half7'+r['group_id']))
for name,a in [('D1',d1),('half',d1+extra[:len(extra)//2]),('D2',d1+extra)]:lines('data/'+name+'.jsonl',a)
leco=Path('cache/LeCoQA.train.json')
assert digest(leco)==read(root/'b11_round3_plan/leco_overlap.json')['sha256']
assert 'MIT License' in Path('cache/leco-license').read_text()
byq={norm(r['question']):r for r in train}
aux=[]
for r in read(leco):
 p=byq.get(norm(r['问题']))
 if not p:continue
 if not isinstance(r.get('答案文本'),str) or not isinstance(r.get('相关法规'),dict) or not r['相关法规']:counts['leco/incomplete']+=1;continue
 text=r['答案文本'].strip()
 if not valid(text) or not text or len(text)>480:continue
 if set(r['match_name'])!=set(p['gold']):continue
 if not all(key(n) in laws() and matches(dict(name=n,body=b.replace('\\n','\n'))) for n,b in r['相关法规'].items()):continue
 if refs(text)-targets(p):continue
 aux.append(dict(parent_id=p['id'],source='LeCoQA',license='MIT',group_id=p['group_id'],question_hash=p['question_hash'],answer=text,fold=p['fold'],label_type='auxiliary',reviewed=False))
lines('data/leco.jsonl',aux)
save('manifests/isolation.json',dict(groups=dict(counts),historical_protected=len(held),train=len(train),leco=len(aux),fold=dict(Counter(x['fold'] for x in train)),multi=sum(len(x['gold_keys'])>1 for x in train),train_hash=digest('data/D2.jsonl'),version='STARD snapshot',method='NFKC and strip nonword, 128 permutations, CLS cosine, greedy protected then D1 then recovered'))
print(read('manifests/isolation.json'))
