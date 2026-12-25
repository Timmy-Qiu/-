from suite import *
from seal import verify,stage
from gain import decision
from upgrade import Retriever
from collections import defaultdict
def questions(part):
 if part=='dev':
  answerable=[{k:x[k] for k in ('id','group_id','question','source')} for x in read('../rag_v5/data/audit/split.json') if x['split']=='dev']
  missing=[dict(id=x['id'],source=x['source'],group_id=x['group_id'],question=x['messages'][1]['content']) for x in rows(S/'dev.jsonl') if x['source']=='unanswerable']
  assert (len(answerable),len(missing))==(64,24)
  return answerable+missing
 core=list(rows(D/'core.jsonl'))
 assert collections.Counter(x['source'] for x in core)==dict(stard=150,CMMLU=300,unanswerable=36)
 return core
def retrieval(part,pool,work):
 need=[r for r in pool if r['source']!='CMMLU']
 v5=read('../rag_v5/data/'+part+'_hits.json')
 path=work/'retrieved.json'
 if not path.exists():
  model=Retriever()
  data={}
  for i in range(0,len(need),8):
   batch=need[i:i+8]
   for r,h in zip(batch,model.query([x['question'] for x in batch]),strict=True):
    uid=r['id'];data[uid]=h
    assert h['query']==sha(r['question'])
    if uid in v5:assert h['query']==v5[uid]['query']
  del model;gc.collect();torch.cuda.empty_cache()
  save(path,data)
 upgraded=read(path)
 if any(r['id'] not in v5 for r in need):
  with contextlib.chdir(root.parent/'rag_v5'):
   from live5 import Pipeline
   import jieba
   jieba.dt.tmp_dir=str(root/'data')
   pipe=Pipeline()
   for r in need:
    if r['id'] not in v5:v5[r['id']]=pipe.run(r['question'])[0]
   del pipe
  gc.collect();torch.cuda.empty_cache()
 for r in need:assert v5[r['id']]['query']==upgraded[r['id']]['query']==sha(r['question'])
 return v5,upgraded
def generate(t,m,questions,hits,part,mode,closed,guard):
 from safety import factual
 v5,up=hits
 gate=read('indexes/gain.json')
 batch=[]
 for r in questions:
  uid=r['id'];q=r['question'];general=r['source']=='CMMLU'
  route=mode;ev=[]
  if general:route='closed'
  elif mode in ['gain','verified']:
   c=closed[uid]['prediction'];h=v5[uid]
   if mode=='gain':route=decision(q,c,h['best'],gate)
   else:
    ref=citation(c);agree=ref and ref in {citation(cite(d['name'])) for d in h['best']}
    route='P3' if agree or h['prob']>=.55 else 'closed'
  elif mode=='retry':route='upgraded' if v5[uid]['prob']<.55 else 'three'
  if route in ('one','three','P3'):ev=v5[uid]['best'][:1 if route=='one' else 3]
  elif route=='upgraded':ev=up[uid]['best']
  elif route=='dense':ev=up[uid]['dense']
  if route=='P3':q='辨明主体、行为及例外条件，核实适用范围后回答。'+q
  x,meta=prompt(t,dict(question=q,source='CMMLU' if general else 'stard'),ev,96)
  batch.append((dict(id=uid,group_id=r['group_id'],source=r['source'],task=r.get('task','citation'),blocked=bool(guard and not general and factual(r["question"])),route=route,evidence=[h["chunk_id"] for h in ev],visible_names=[h["name"] for h in ev if h["chunk_id"] in meta["visible"]],**meta),x))
 return batch
@torch.inference_mode()
def predict(t,m,batch):
 t.padding_side='left';m.eval()
 z=t.pad([dict(input_ids=x) for _,x in batch],padding=True,return_tensors='pt').to('cuda')
 with torch.autocast('cuda',torch.bfloat16):
  out=m.generate(input_ids=z.input_ids,attention_mask=z.attention_mask,max_new_tokens=96,do_sample=False,pad_token_id=t.pad_token_id)
 result=[]
 for (r,_),y in zip(batch,out[:,z.input_ids.shape[1]:],strict=True):
  raw=redact(t.decode(y,skip_special_tokens=True).strip())
  result.append(dict(r,raw=raw,prediction='资料不足' if r['blocked'] else raw))
 return result
def main(part):
 cfg=verify(part)
 assert cfg["batch"]==4
 work=Path('results')/part;work.mkdir(exist_ok=True)
 if (work/'complete.json').exists():raise SystemExit('batch already complete')
 sig=digest(stage(part))
 if not (work/'started.json').exists():save(work/'started.json',dict(seal=sig,utc=now()))
 assert read(work/'started.json')['seal']==sig
 sys.path[:0]=[str(Path('data/ragdeps').resolve()),str(Path('../rag_v5/src').resolve())]
 pool=questions(part)
 assert len({r['id'] for r in pool})==len(pool)
 hits=retrieval(part,pool,work)
 plan=defaultdict(list)
 for a in cfg['arms']:
  for tag in a['tags']:plan[tag].append(a)
 for tag,arms in plan.items():
  print(now(),part,tag,flush=True)
  seed_all(7);t,m=restore(tag)
  closed={}
  for a in sorted(arms,key=lambda x:x['mode']!='closed'):
   mode=a['mode'];name=a['name']
   items=pool if mode=='closed' else [r for r in pool if r['source']!='CMMLU']
   root=work/name/tag;root.mkdir(parents=True,exist_ok=True)
   records=generate(t,m,items,hits,part,mode,closed,a.get('guard',False))
   print(now(),name,len(records),flush=True)
   out=[]
   for i in range(0,len(records),4):
    path=root/f'batch_{i}.jsonl'
    if not path.exists():
     try:pred=predict(t,m,records[i:i+4])
     except TimeoutError:pred=[dict(meta,prediction='',timeout=True) for meta,x in records[i:i+4]]
     lines(path,pred)
    preds=list(rows(path))
    assert [x['id'] for x in preds]==[x[0]['id'] for x in records[i:i+4]]
    out.extend(preds)
   assert len(out)==len(items)
   lines(root/'predictions.jsonl',out)
   if mode=='closed':closed={r['id']:r for r in out}
  del m,t;gc.collect();torch.cuda.empty_cache()
 save(work/'complete.json',dict(seal=sig,utc=now(),outputs={str(p):digest(p) for p in work.glob('*/*/predictions.jsonl')}))
if __name__=='__main__':main(sys.argv[1])
