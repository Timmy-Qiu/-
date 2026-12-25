from corpus3 import *
from net import load,seed_all,sync,torch
from infer import prompt
from metrics import measures
from contextlib import nullcontext
def setup(s,weights=None):
 seed_all(7)
 t,m=load(s,training=bool(weights))
 if weights:
  d=torch.load(weights,weights_only=True,map_location='cpu',mmap=True)
  ps={n:p for n,p in m.named_parameters() if p.requires_grad}
  assert ps.keys()==d['weights'].keys()
  with torch.no_grad():
   for n,p in ps.items():
    v=d['weights'][n]
    assert v.shape==p.shape and v.dtype==p.dtype
    p.copy_(v)
  m.requires_grad_(False)
 m.eval()
 return t,m
def build(t,q,ev,choice=False):
 if choice:
  ev=[dict(x,name=str(i+1)+'. '+x['name']) for i,x in enumerate(ev)]
  q+='\n仅输出最适用的资料编号，依据不足只输出0。'
 while True:
  a,meta=prompt(t,dict(question=q,source='choice' if choice else 'stard'),ev,96)
  if not meta['partial']:break
  ev=ev[:-1]
 return a,meta
@torch.inference_mode()
def predict(t,m,items,batch=4,mode='free',trace=False,source='stard'):
 m.eval()
 rows_out=[]
 for i in range(0,len(items),batch):
  group=items[i:i+batch]
  start=sync()
  prompts=[build(t,q,ev,mode!='free') if source=='stard' else prompt(t,dict(question=q,source=source),ev,96) for uid,q,ev in group]
  z=t.pad([{'input_ids':x} for x,_ in prompts],padding=True,return_tensors='pt').to('cuda')
  probs=None
  with torch.autocast('cuda',torch.bfloat16):
   if mode=='prob':
    logits=m(input_ids=z.input_ids,attention_mask=z.attention_mask,use_cache=False,logits_to_keep=1).logits[:,-1].float()
    digits=[ids(t,str(j)) for j in range(9)]
    assert all(len(x)==1 for x in digits)
    scores=logits[:,[x[0] for x in digits]]
    for j,(_,meta) in enumerate(prompts):scores[j,len(meta['visible'])+1:]=-torch.inf
    probs=scores.softmax(-1).tolist()
    answers=[str(j) for j in scores.argmax(-1).tolist()]
   else:
    gen=m.generate(input_ids=z.input_ids,attention_mask=z.attention_mask,do_sample=False,max_new_tokens=96,pad_token_id=t.pad_token_id,use_cache=True)
    answers=[t.decode(x,skip_special_tokens=True).strip() for x in gen[:,z.input_ids.shape[1]:]]
  elapsed=sync()-start
  for j,((uid,q,ev),(tok,meta),raw) in enumerate(zip(group,prompts,answers,strict=True)):
   pred=raw
   if mode!='free':
    pred='资料不足' if raw in ('资料不足','0') else ''
    if raw in [str(k+1) for k in range(len(meta['visible']))]:pred=cite(ev[int(raw)-1]['name'])
   rows_out.append(dict(id=uid,raw=redact(raw),prediction=redact(pred),probs=probs[j] if probs else None,**meta,visible_names=[x['name'] for x in ev if x['chunk_id'] in meta['visible']],candidates=[x['chunk_id'] for x in ev],tokens=len(tok),output_tokens=len(ids(t,raw)),batch_time=elapsed,seconds=elapsed/len(group),prompt_ids=tok if trace else None))
 return rows_out
def metrics(data,pool):
 g={r['id']:targets(r) for r in pool}
 assert len(g)==len(data) and set(g)=={x['id'] for x in data}
 stats=collections.Counter()
 for x in data:
  a=g[x['id']]
  pred=x['prediction']
  hit=citation(pred) in a
  vis={key(n) for n in x['visible_names']}-{None}
  stats.update(n=1,strict=int(hit),refuse=int(pred=='资料不足'),covered=int(bool(vis&a)),wrong_visible=int(bool(vis&a) and not hit),outside=int(bool(x['candidates'] and refs(pred)-vis)),truncated=int(x['truncated'] or x['partial']))
 return dict(stats)
