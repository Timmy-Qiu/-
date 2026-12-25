"""Independent timed arms. C and E descend from the exact same M; D starts at P."""
from objectives import *
from validate3 import *
arm=sys.argv[1];seed=int(sys.argv[2]);extended=len(sys.argv)>3
assert arm in 'MCDE' and len(arm)==1 and (not extended or arm in ['C','E'])
duration=3000 if arm in 'MD' else 600
scale='4B'
d=Path('checkpoints')/('4B_'+arm+'_'+str(seed)+('_quality' if extended else ''));d.mkdir(exist_ok=True)
last=d/'last.pt';parent=None
if extended:parent=Path(sys.argv[3])
elif arm!='M':parent=Path('checkpoints')/('4B_'+('P' if arm=='D' else 'M')+'_'+str(seed))/'end.pt'
files=['src/'+x+'.py' for x in ['budget','core3','objectives','tasks3','predict','validate3']]+['data/'+x+'.jsonl' for x in ('preferences','D2','safety0','general0','general1','safety1','val')]+['configs/protocol.json','indexes/D2.json']
if parent:files.append(str(parent))
if arm=='E':files.append('manifests/preferences.json')
hashes={f:digest(f) for f in files}
ident=sha(js(hashes)+d.name)
if (d/'done.json').exists():
 assert read(d/'done.json')['identity']==ident
 sys.exit()
t,m,p,opt=init(scale,seed)
if parent:restore(parent,p)
ev=Validator(t)
dataset=Dataset(t,'budget',seed)
base=stamp(m)
save(d/'config.json',dict(identity=ident,hashes=hashes,parent=str(parent),base=base,seconds=duration,lr=5e-6 if arm=='E' else 1.e-4,rank=8,alpha=16,arm=arm,seed=seed,extended=extended))
st=dict(seconds=0.,step=0,epoch=0,cursor=0,eval_s=0.,history=[],inputs=0,targets=0,ref_s=0.)
if arm=='E':
 # Log probabilities of both complete continuations under the frozen parent.
 # Compute in eval mode. The checkpointed policy also disables dropout below.
 pairs=list(rows('data/preferences.jsonl'))
 ds=docs();num=[ids(t,str(j))[0] for j in range(4)]
 def score_batch(b):
  z,y=forward(t,m,[v for r in b for v in (r['yes'],r['no'])])
  lp=-nll(z,y).sum(1).reshape(-1,2)
  return lp,z[::2,0][:,num].log_softmax(-1)
 ref=d/'ref.json'
 if ref.exists():
  cache=read(ref);assert cache['identity']==ident
 else:
  m.eval();start=sync();samples=[]
  with torch.no_grad():
   for r in pairs:
    evs=[ds[j] for j in r['ev']]
    q,meta=build(t,r['question'],evs,True)
    assert meta['prompt_hash']==r['prompt_hash'] and len(meta['visible'])==3
    assert r['chosen']!=r['rejected'] and r['chosen']==str(r['correct'])
    aux=dict(id=r['parent_id'])
    samples.append(dict(id=r['parent_id'],yes=record(t,aux,'dpo',q,r['chosen']),no=record(t,aux,'dpo',q,r['rejected'])))
   for i in range(0,len(samples),4):
    b=samples[i:i+4];lp,cond=score_batch(b)
    for r,a,z in zip(b,lp.tolist(),cond.tolist()):
     assert len(r['yes']['y'])==len(r['no']['y'])==2
     r.update(ref=a,ref_cond=z)
  cache=dict(seconds=sync()-start,identity=ident,samples=samples)
  assert stamp(m)==base
  save(ref,cache)
 meta=read('manifests/preferences.json')
 assert meta['hash']==hashes['data/preferences.jsonl']
 st['ref_s']=cache['seconds'];st['sample_s']=meta['seconds'];st['seconds']=st['ref_s']+st['sample_s']
 assert st['seconds']<duration
 samples=cache['samples']
 def dpo(batch):
  m.train()
  for module in m.modules():
   if isinstance(module,torch.nn.Dropout):module.eval()
  total=collections.Counter()
  for j in range(0,len(batch),4):
   b=batch[j:j+4]
   lp,z=score_batch(b)
   old=torch.tensor([x['ref'] for x in b],device='cuda')
   ref_cond=torch.tensor([x['ref_cond'] for x in b],device='cuda')
   margin=lp[:,0]-lp[:,1]
   change=margin-old[:,0]+old[:,1]
   kl=(z.exp()*(z-ref_cond)).sum(1)
   loss=-F.logsigmoid(.1*change).sum()/len(batch)
   loss.backward()
   total.update(loss=loss.item(),margin=margin.detach().sum().item()/len(batch),adv=change.detach().sum().item()/len(batch),kl_ID=kl.detach().sum().item()/len(batch),accuracy=(margin>0).sum().item()/len(batch),targets=4*len(b),inputs=2*sum(len(r['yes']['x']) for r in b))
  return dict(total)
if last.exists():st=restore(last,p,opt,ident)
probes=([900,1800,3000] if arm=='M' else [300,1200,3000] if arm=='D' else [600])
def probe(budget):
 name='end' if budget==duration else 'sec'+str(budget)
 res=ev.run(t,m,d/name,scale,False)
 st['eval_s']+=res['seconds']
 st['history'].append(dict(budget=budget,seconds=st['seconds'],step=st['step'],stamp=stamp(m),result=res))
 commit(d/(name+'.pt'),p,None,st,ident)
 commit(last,p,opt,st,ident)
 print('curve',st['history'][-1])
epoch=-1
while len(st['history'])<len(probes):
 goal=probes[len(st['history'])]
 if st['seconds']>=goal:
  probe(goal);continue
 start=sync()
 if epoch!=st['epoch']:
  epoch=st['epoch']
  if arm=='E':
   order=samples.copy();random.Random(seed+epoch).shuffle(order)
  else:order=dataset.epoch(epoch)
 batch=order[st['cursor']:st['cursor']+16]
 assert batch
 opt.zero_grad(set_to_none=True)
 if arm=='E':
  res=dpo(batch);lr=5.e-6
 else:
  res=train_step(t,m,scale,batch)
  res['per_task']=res['targets'];res['targets']=sum(res['targets'].values())
  lr=1.e-4*min(1,(st['step']+1)/(.03*math.ceil(len(order)/16)))
 grad=update(p,opt,lr,d/'first.json' if not st['step'] else None)
 st['seconds']+=sync()-start;st['step']+=1;st['cursor']+=len(batch)
 st['inputs']+=res['inputs'];st['targets']+=res['targets']
 if st['cursor']==len(order):st['epoch']+=1;st['cursor']=0
 journal(d/'steps.jsonl',step=st['step'],grad=grad,epoch=epoch,lr=lr,seconds=st['seconds'],ids=[x['id'] for x in batch],**res)
 if st['step']%10==0:print(st['step'],st['seconds'],res);commit(last,p,opt,st,ident)
restore(d/'end.pt',p,ident=ident)
assert stamp(m)==st['history'][-1]['stamp'] and stamp(m)!=base
save(d/'done.json',dict(identity=ident,weights=digest(d/'end.pt'),parent_hash=hashes.get(str(parent)),peak=torch.cuda.max_memory_allocated(),**st))
