from common import *
def artifacts(conf):
 files=[Path(p) for p in ('configs/protocol.md','configs/finals.json','manifests/environment.txt','manifests/rag_environment.txt','manifests/audit.json','manifests/input.sha256','manifests/isolation.json','indexes/gain.json','../rag_v5/configs/final_lock.json','../legal_b11_budget_v3/configs/lock.json')]
 files+=[Path('indexes/qwen4/config.json'),Path('../rag_v4/data/clean.sqlite'),S/'dev.jsonl',Path('../rag_v5/configs/ensemble.json'),Path('../rag_v5/indexes/emb/best.npy'),Path('env.sh')]
 files+=sorted(Path('checkpoints/Qwen3-Embedding-4B').glob('*.json'))
 files+=sorted(Path('tests').glob('*.py'))
 files+=sorted(Path('src').glob('*.sh'))
 files+=[Path('results/standard/selection.json')]
 files+=sorted(Path('src').glob('*py'))
 files+=sorted(Path('data').glob('*.jsonl'))
 files+=sorted(Path('indexes/qwen4').glob('[0-9]*.npy'))
 files+=sorted(Path('checkpoints/Qwen3-Embedding-4B').glob('*.safetensors'))
 files+=[Path('../rag_v5/data/audit/split.json'),Path('../rag_v5/data/dev_hits.json'),Path('../rag_v5/data/test_hits.json'),D/'core.jsonl',S/'test_gold.jsonl']
 for arm in conf['arms']:
  for tag in arm['tags']:
   if tag in ('A','C','27B_A','27B_C'):continue
   folder=Path('checkpoints')/tag
   assert (folder/'done.json').exists()
   files.extend([folder/n for n in ['best.pt','done.json','config.json']])
 return sorted(set(files))
def verify_history():
 for p,v in read('manifests/audit.json').items():
  if not v['ok']:raise RuntimeError(p)
  if len(v['actual'])==40:
   z=Path(p);current=hashlib.sha1(f'blob {z.stat().st_size}\0'.encode()+z.read_bytes()).hexdigest()
  else:current=digest(p)
  if current!=v['actual']:raise RuntimeError('historical file changed '+p)
def stage(part):
 assert part in ('dev','test')
 return Path('manifests')/(part+'_sealed.json')
def freeze(part):
 p=stage(part)
 if p.exists():raise RuntimeError('sealed already')
 if part=='test':
  assert stage('dev').exists() and Path('results/dev/complete.json').exists()
 conf=read('configs/'+part+'_arms.json')
 assert conf['arms'] and conf['seeds']==[7,42,2026]
 assert len({a['name'] for a in conf['arms']})==len(conf['arms'])
 for a in conf['arms']:
  assert re.fullmatch('[a-zA-Z0-9_-]+',a['name'])
  assert a['mode'] in ['closed','one','three','P3','upgraded','dense','gain','verified','retry']
  if len(a['tags'])==1:assert a['tags'][0] in ['A','27B_A']
  else:
   assert len(a['tags'])==3
   for tag,seed in zip(a['tags'],conf['seeds']):
    if tag not in ('C','27B_C'):assert read(Path('checkpoints')/tag/'config.json')['settings']['seed']==seed
 if part=='test':
  dev=verify('dev')
  assert conf['development']==digest('results/dev/summary.json') and conf['dev_seal']==digest(stage('dev'))
  assert all(a in dev['arms'] for a in conf['arms'])
 verify_history()
 files={str(f):digest(f) for f in artifacts(conf)}
 payload=dict(stage=part,config=conf,files=files,created=now())
 with p.open('x') as f:f.write(js(payload)+'\n')
 print(p,digest(p))
def verify(part):
 p=stage(part);payload=read(p);assert part==payload['stage']
 for f,h in payload['files'].items():assert digest(f)==h,f
 return payload['config']
if __name__=='__main__':freeze(sys.argv[1])
