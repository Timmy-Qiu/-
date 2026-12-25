from validate import evaluate
from common import *
from net import load,seed_all,Qwen3_5ForConditionalGeneration as Q,AutoTokenizer,get_peft_model,LoraConfig
import torch,math,random,argparse
ap=argparse.ArgumentParser()
ap.add_argument('method',choices=['nf4all','nf4','qv','all','full'])
ap.add_argument('--scale',default='4B')
ap.add_argument('--pool',default='clean')
ap.add_argument('--seed',type=int,default=7)
ap.add_argument('--lr',type=float)
ap.add_argument('--rank',type=int,default=16)
args=ap.parse_args()
s=args.scale;seed_all(args.seed)
full=args.method=='full'
lr=args.lr or (2e-6 if full else 1e-4)
parent=os.getenv('CPT_PARENT')
tag=f'{s}_{args.method}_{args.pool}_{args.seed}_{lr}_{args.rank}'
if parent:tag+='_'+Path(parent).parent.name
folder=Path('checkpoints')/tag;folder.mkdir(exist_ok=True)
last=folder/'last.pt';best=folder/'best.pt'
data=list(rows('data/'+args.pool+'.jsonl'))
identity=sha(js(vars(args))+digest('data/'+args.pool+'.jsonl')+digest('src/train27.py'))
if (folder/'done.json').exists():
 assert read(folder/'done.json')['identity']==identity
 sys.exit()
from extended import load_all_nf4
if args.method=='nf4all':t,m=load_all_nf4(s,args.rank)
elif args.method=='nf4':t,m=load(s,training=True)
else:
 t=AutoTokenizer.from_pretrained(model(s))
 device={'':0}
 if full and s=='4B':
  assert torch.cuda.device_count()==2
  n=json.loads((model(s)/'config.json').read_text())['text_config']['num_hidden_layers']
  device={'model.visual':0,'model.language_model.embed_tokens':0,'model.language_model.rotary_emb':0,'model.language_model.norm':1,'lm_head':0}
  device.update({f'model.language_model.layers.{i}':int(i>=n//2-3) for i in range(n)})
 m=Q.from_pretrained(model(s),dtype=torch.float32 if full else torch.bfloat16,device_map=device,local_files_only=True)
 m.model.visual.requires_grad_(False)
 if not full:
  mods=[n for n,v in m.named_modules() if 'language_model.' in n and isinstance(v,torch.nn.Linear) and (args.method=='all' or n.endswith(('self_attn.q_proj','self_attn.v_proj')))]
  rank=args.rank if args.method=='all' else 8
  assert mods and (args.method!='all' or any('linear_attn' in n for n in mods))
  m=get_peft_model(m,LoraConfig(r=rank,lora_alpha=2*rank,lora_dropout=.05,target_modules=mods,task_type='CAUSAL_LM'))
params={n:p for n,p in m.named_parameters() if p.requires_grad}
if parent:
 identity=sha(identity+digest(parent))
 d=torch.load(parent,weights_only=True,map_location='cpu',mmap=True)
 assert d['weights'].keys()==params.keys()
 with torch.no_grad():
  for n,p in params.items():p.copy_(d['weights'][n])
 del d
assert params and not any('visual' in n for n in params)
if full:assert all(p.requires_grad for n,p in m.named_parameters() if 'visual' not in n)
opt=torch.optim.AdamW(params.values(),lr=lr,fused=True)
assert {id(p) for p in params.values()}=={id(p) for g in opt.param_groups for p in g['params']}
save(folder/'config.json',dict(identity=identity,settings=vars(args),trainable=sum(p.numel() for p in params.values()),shapes={n:list(p.shape) for n,p in params.items()}))
def snapshot(path,state):
 tmp=path.with_suffix('.tmp')
 torch.save(dict(weights={n:p.detach() for n,p in params.items()},opt=opt.state_dict() if path==last else None,state=state,rng=torch.cuda.get_rng_state_all(),identity=identity),tmp)
 tmp.replace(path)
def restore(path):
 d=torch.load(path,map_location='cpu',mmap=True,weights_only=True)
 assert d['identity']==identity and d['weights'].keys()==params.keys()
 with torch.no_grad():
  for n,p in params.items():p.copy_(d['weights'][n])
 if d['opt']:opt.load_state_dict(d['opt'])
 torch.cuda.set_rng_state_all(d['rng'])
 return d['state']
st=restore(last) if last.exists() else dict(q=0,score=[-1,-99],stale=0,retry=False,step=0)
while True:
 q=st['q']
 if st['stale']>=4:
  if st['retry']:break
  restore(best);opt.state.clear();st.update(stale=0,retry=True,step=0)
 order=list(range(len(data)));random.Random(args.seed+q//4).shuffle(order)
 order=order[len(data)*(q%4)//4:len(data)*(q%4+1)//4]
 m.train()
 for i in range(0,len(order),8):
  batch=[data[j] for j in order[i:i+8]]
  nt=sum(sum(l!=-100 for l in r['labels']) for r in batch)
  total=0;opt.zero_grad(set_to_none=True)
  for j in range(0,len(batch),2):
   rr=batch[j:j+2];width=max(len(r['ids']) for r in rr)
   def pad(k,v):return torch.tensor([r[k]+[v]*(width-len(r[k])) for r in rr],device='cuda')
   x=pad('ids',t.pad_token_id);y=pad('labels',-100)
   with torch.autocast('cuda',torch.bfloat16):
    loss=m(input_ids=x,attention_mask=x.ne(t.pad_token_id).long(),labels=y,use_cache=False).loss*(y!=-100).sum()/nt
   loss.backward();total+=loss.item()
  norm=torch.nn.utils.clip_grad_norm_(params.values(),1,error_if_nonfinite=True)
  st['step']+=1;progress=st['step']/(3*math.ceil(len(data)/8))
  rate=lr*(.5 if st['retry'] else 1)*min(progress/.03,.1+.9*(1+math.cos(math.pi*max(0,min(1,(progress-.03)/.97))))/2)
  for g in opt.param_groups:g['lr']=rate
  if q==0 and i==0:
   grads={n:p.grad.norm().item() for n,p in params.items()}
   before={n:p.detach().flatten()[::1009].clone() for n,p in params.items()}
  opt.step()
  if q==0 and i==0:
   save(folder/'update.json',dict(grad=grads,delta={n:(before[n]-p.detach().flatten()[::1009]).abs().max().item() for n,p in params.items()}))
  journal(folder/'steps.jsonl',quarter=q,lr=rate,loss=total,grad=norm.item(),tokens=nt,ids=[r['id'] for r in batch])
  print(q,i,round(total,4),nt,flush=True)
 opt.zero_grad(set_to_none=True)
 score=evaluate(m,t,tag+f'_q{q}',batch=4 if s=='27B' else 8)
 value=[score['strict'],-score['refusal']]
 st['q']+=1;st['stale']+=1
 if value>st['score']:
  st.update(score=value,stale=0,best=q)
  snapshot(best,st)
 snapshot(last,st)
 save(folder/'progress.json',st)
restore(best)
final=evaluate(m,t,tag+'_reload',batch=4)
assert [final['strict'],-final['refusal']]==st['score']
save(folder/'done.json',dict(st,identity=identity))
