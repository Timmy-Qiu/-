from objectives import *
from validate3 import *
from querytrain_material import *
scale,arm,seed,*opts=sys.argv[1:];seed=int(seed)
rank=16 if 'r16' in opts else 8
dose=next((x for x in opts if x.startswith('dose')),None)
parent=Path('checkpoints/4B_dose_7')/(dose[4:]+'.pt') if dose else None
tag='_'.join([scale,arm,str(seed),'r'+str(rank)]+([dose] if dose else []))
d=Path('checkpoints')/tag;d.mkdir(exist_ok=True)
last=d/'last.pt'
files=['src/'+x+'.py' for x in ('quality_query','querytrain_material','adapt','validate3','predict','objectives','tasks3','core3')]+['data/'+x+'.jsonl' for x in ['D2','D1','half','leco','ground','safety0','safety1','general0','general1','preferences','val']]+['indexes/D2.json','configs/protocol.json']
files.extend(['results/query_sweep.json',str(adapt.folder(seed)/f'{adapt.chosen()}.json')])
if parent:files.append(str(parent))
hashes={f:digest(f) for f in files};identity=sha(js(hashes)+tag)
if (d/'done.json').exists():
 assert read(d/'done.json')['identity']==identity
 sys.exit()
t,m,p,opt=init(scale,seed,rank)
if parent:restore(parent,p)
data=QueryDataset(t,arm,seed);ev=QueryValidator(t,seed)
st=dict(best={},stale=0,retry=False,step=0,seconds=0.,q=0,cursor=0,epochs=0,eval_s=0.,start=stamp(m))
if last.exists():st=restore(last,p,opt,identity)
save(d/'config.json',dict(tag=tag,identity=identity,files=hashes,params=sum(x.numel() for x in p.values()),start=st['start'],parent=str(parent),rank=rank,scale=scale,seed=seed,arm=arm,alpha=rank*2))
print(tag,identity,st)
epoch=-1
while True:
 q=st['q']
 if dose and q==4:break
 if st['stale']>=4 and not dose:
  if st['retry']:break
  restore(d/('rag.pt' if data.choice else 'closed.pt'),p,ident=identity)
  opt.state.clear();st.update(stale=0,retry=True)
 if epoch!=q//4:
  epoch=q//4;records=data.epoch(epoch)
  print('epoch',epoch,len(records))
  lines(d/f'order{epoch}.jsonl',[dict(id=x['id'],task=x['task'],prompt=sha(js(x['x'])),targets=len(x['y']),correct=x.get('good'),mode=x.get('mode')) for x in records])
 n=math.ceil(len(records)/16)
 start_i=n*(q%4)//4;end_i=n*(q%4+1)//4
 for i in range(start_i+st['cursor'],end_i):
  start=sync();batch=records[i*16:(i+1)*16]
  opt.zero_grad(set_to_none=True)
  sub=train_step(t,m,scale,batch)
  lr=1e-4*(.5 if st['retry'] else 1)*min(1,(st['step']+1)/(.03*n))
  g=update(p,opt,lr,d/'first.json' if st['step']==0 else None)
  st['seconds']+=sync()-start;st['step']+=1;st['cursor']+=1
  journal(d/'steps.jsonl',step=st['step'],q=q,grad=g,lr=lr,seconds=st['seconds'],ids=[x['id'] for x in batch],**sub)
  print(q,i,round(sub['loss'],5),round(st['seconds'],2))
  if st['step']%5==0:commit(last,p,opt,st,identity)
 commit(last,p,opt,st,identity)
 v=ev.run(t,m,d/f'q{q+1}',scale,data.choice)
 st['q']+=1;st['cursor']=0;st['eval_s']+=v['seconds'];st['stale']+=1
 better=[]
 for k in ['closed','rag']:
  s=score(v,k)
  if k not in st['best'] or s>st['best'][k]['score']:
   st['best'][k]=dict(score=s,q=q+1,stamp=stamp(m));better.append(k);st['stale']=0
 for k in better:commit(d/(k+'.pt'),p,None,st,identity)
 save(d/f'q{q+1}'/'summary.json',dict(**v,state=st));print('VALID',v,st['stale'])
 commit(last,p,opt,st,identity)
if dose:commit(d/'end.pt',p,None,st,identity)
for k in ['closed','rag']:
 path=d/(k+'.pt');restore(path,p,ident=identity);assert stamp(m)==st['best'][k]['stamp']
 st['best'][k]['sha256']=digest(path)
save(d/'done.json',dict(identity=identity,peak=torch.cuda.max_memory_allocated(),**st))
