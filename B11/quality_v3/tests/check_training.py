from core3 import *
from paired3 import hits
def verify(d):
 cfg=read(d/'config.json');st=read(d/'done.json')
 assert cfg['identity']==st['identity']
 assert all(digest(f)==h for f,h in cfg['files'].items())
 logs=list(rows(d/'steps.jsonl'))
 steps={r['step']:r for r in logs}
 assert set(steps)==set(range(1,st['step']+1))
 seen=collections.defaultdict(set);tasks=collections.Counter();y=collections.Counter()
 for v in steps.values():
  tasks.update(v['counts']);y.update(v['targets'])
  assert all(math.isfinite(v[k]) for k in ('grad','loss','lr'))
  assert len(v['ids'])<=16
 valid={};history=[]
 for i in range(1,st['q']+1):
  z=d/f'q{i}';r=read(z/'summary.json')
  order=list(rows(d/f'order{(i-1)//4}.jsonl'))
  for rec in order:seen[rec['task']].add(rec['id'])
  n=math.ceil(len(order)/16)
  assert [u for v in steps.values() if v['q']==i-1 for u in v['ids']]==[a['id'] for a in order[16*(n*((i-1)%4)//4):16*(n*((i-1)%4+1)//4)]]
  for track in ['closed','rag']:
   assert sum(hits(z/(track+'.jsonl'),val()).values())==r[track]['strict']
  history.append(r)
 for track in ['closed','rag']:
  k=st['best'][track];f=d/(track+'.pt')
  assert digest(f)==k['sha256'] and history[k['q']-1][track]['strict']==k['score'][1]
  obj=torch.load(f,map_location='cpu',mmap=True,weights_only=True)
  assert obj['identity']==cfg['identity']
  h=hashlib.sha256()
  for name,v in obj['weights'].items():
   assert cfg['rank'] in v.shape and 'self_attn' in name and 'lora_' in name and 'visual' not in name
   h.update(v.float().numpy().tobytes())
  assert h.hexdigest()==k['stamp']!=cfg['start']
  valid[track]=dict(path=str(f.resolve()),q=k['q'],sha256=k['sha256'],strict=k['score'][1])
 if '_dose' not in d.name:assert st['retry'] and st['stale']>=4
 else:assert st['q']==4 and (d/'end.pt').exists()
 result=dict(name=d.name,steps=st['step'],duplicates=len(logs)-len(steps),targets=y,exposure=tasks,unique={k:len(v) for k,v in seen.items()},best=valid,training_s=st['seconds'],eval_s=st['eval_s'],peak=st['peak'])
 save('results/train_audit/'+d.name+'.json',result)
 print(d.name,st['step'],tasks,y,[(k,v['strict']) for k,v in valid.items()])
for f in sorted(Path('checkpoints').glob('*_r*/done.json')):verify(f.parent)
