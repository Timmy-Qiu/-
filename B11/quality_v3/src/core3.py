from corpus3 import *
import net
from net import torch,seed_all,sync,params,stamp,random,math,np
import torch.nn.functional as F
def init(scale,seed,rank=8):
 seed_all(seed)
 config=net.LoraConfig
 if rank!=8:
  net.LoraConfig=lambda **kw:config(**(kw|dict(r=rank,lora_alpha=2*rank)))
 try:t,m=net.load(scale,training=True)
 finally:net.LoraConfig=config
 p={n:x for n,x in m.named_parameters() if x.requires_grad}
 assert len(p)==len(params(m)) and all(rank in v.shape for v in p.values())
 return t,m,p,torch.optim.AdamW(p.values(),lr=1e-4,fused=True)
def atomic(path,obj):
 tmp=path.with_suffix('.tmp')
 torch.save(obj,tmp);tmp.replace(path)
def commit(path,p,opt,state,ident):
 atomic(path,dict(weights={n:x.detach() for n,x in p.items()},opt=opt.state_dict() if opt else None,state=state,cpu=torch.get_rng_state(),cuda=torch.cuda.get_rng_state(),identity=ident))
def restore(path,p,opt=None,ident=None):
 obj=torch.load(path,weights_only=True,map_location='cpu',mmap=True)
 if ident:assert obj['identity']==ident
 assert p.keys()==obj['weights'].keys()
 with torch.no_grad():
  for n,x in p.items():x.copy_(obj['weights'][n])
 if opt:
  opt.load_state_dict(obj['opt']);torch.set_rng_state(obj['cpu']);torch.cuda.set_rng_state(obj['cuda'])
 return obj['state']
def update(p,opt,lr,first=None):
 if first:
  start={n:x.detach().clone() for n,x in p.items()}
  grads={n:x.grad.norm().item() for n,x in p.items()}
 norm=torch.nn.utils.clip_grad_norm_(p.values(),1,error_if_nonfinite=True).item()
 for g in opt.param_groups:g['lr']=lr
 opt.step()
 if first:
  delta={n:(x.detach()-start[n]).abs().max().item() for n,x in p.items()}
  assert max(delta.values())>0
  save(first,dict(grad=grads,delta=delta,shapes={n:list(x.shape) for n,x in p.items()}))
 return norm
