from core3 import *
seed=int(sys.argv[1]);timed=len(sys.argv)>2
folder=Path('checkpoints')/(('4B_P_' if timed else '4B_dose_')+str(seed))
folder.mkdir(exist_ok=True)
last=folder/'last.pt'
files=[Q/'data'/('cpt_'+s+'.jsonl') for s in ('clean','dev')]
ident=sha(js([seed,timed]+[digest(p) for p in files+[Path(__file__),Path('src/core3.py')]]))
if (folder/'done.json').exists():
 assert read(folder/'done.json')['identity']==ident
 sys.exit()
t,m,p,opt=init('4B',seed)
def flatten(pool):
 a=[];b=[];c=[]
 for x in pool:
  ids_=x['ids']
  a.extend(ids_[:-1]);b.extend(ids_[1:]);c.extend([x['id']]*(len(ids_)-1))
 return a,b,c
train,dev=[list(rows(f)) for f in files]
assert not {x['group_id'] for x in train}&{x['group_id'] for x in dev}
random.Random(seed).shuffle(train)
a,b,c=flatten(train);da,db,_=flatten(dev)
N=len(a);print(N,len(da),len(set(c)))
assert N==2823015
def accum(x,y,grad):
 total=0
 for i in range(0,len(x),1024):
  u=x[i:i+1024];v=y[i:i+1024];w=512 if len(u)==1024 else len(u)
  tx=torch.tensor(u,device='cuda').view(-1,w);ty=torch.tensor(v,device='cuda')
  with torch.autocast('cuda',torch.bfloat16):
   logits=m(input_ids=tx,use_cache=False).logits
   loss=F.cross_entropy(logits.flatten(0,1).float(),ty,reduction='sum')/len(x)
  if grad:loss.backward()
  total+=loss.item()
  del logits,loss
 return total
state=restore(last,p,opt,ident) if last.exists() else dict(step=0,tokens=0,seconds=0.,history=[])
def measure(tag):
 m.eval();start=sync()
 with torch.no_grad():l=accum(da,db,False)
 result=dict(ppl=math.exp(l),loss=l,articles=len(set(c[:state['tokens']])),tokens=state['tokens'],seconds=state['seconds'],eval_s=sync()-start,step=state['step'],stamp=stamp(m),tag=tag)
 state['history'].append(result)
 dest=folder/(tag+'.pt');commit(dest,p,None,state,ident);result['hash']=digest(dest)
 restore(dest,p,ident=ident);assert stamp(m)==result['stamp']
 commit(last,p,opt,state,ident);print(result)
if not state['history']:measure('zero')
def complete():return state['seconds']>=600 if timed else state['tokens']>=N
while not complete():
 start=sync();m.train();opt.zero_grad(set_to_none=True)
 i=state['tokens']%N
 end=min(i+8192,next(x for x in ([N] if timed else [65536,500000,N]) if x>i))
 lr=5e-5*min(1,(state['step']+1)/3)
 l=accum(a[i:end],b[i:end],True)
 g=update(p,opt,lr,folder/'first.json' if not state['step'] else None)
 state['seconds']+=sync()-start;state['step']+=1;state['tokens']+=end-i
 journal(folder/'steps.jsonl',step=state['step'],loss=l,grad=g,lr=lr,seconds=state['seconds'],tokens=state['tokens'])
 if state['step']%5==0:print(state['step'],state['seconds'],end,l);commit(last,p,opt,state,ident)
 if not timed and end in [65536,500000,N]:measure(str(end))
 if timed and len(state['history'])<4 and state['seconds']>=150*len(state['history']):measure('t'+str(len(state['history'])))
if timed and state['history'][-1]['tag']!='end':measure('end')
if not timed and state['history'][-1]['tag']!=str(N):measure(str(N))
save(folder/'done.json',dict(identity=ident,peak=torch.cuda.max_memory_allocated(),**state))
