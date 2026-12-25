"""Retrieval and answer generation. This module does not read evaluation labels."""
from predict import *
from rank3 import rank,feature,confidence
from retrieve3 import index,retrieve
from embed import Encoder
import numpy as np
from functools import lru_cache
import importlib.util
spec=importlib.util.spec_from_file_location('v2guard',Q/'src/safety.py')
old=importlib.util.module_from_spec(spec);spec.loader.exec_module(old)
datepat=re.compile(r'\d{4}[-./年]\d{1,2}[-./月]\d{1,2}|[\d一二三四五六七八九十]+月[\d一二三四五六七八九十]+[日号]|\d{1,2}[:：]\d{2}')
def block(q):
 q=q.strip()
 if not q:return 'empty'
 last=re.split(r'[。！？!?；;\n]',q.rstrip('。！？!?；;'))[-1]
 if re.search('依法|法定|规则|期限|如何计算|应当|应在|条文|哪一?条|是否可以',last):return None
 private=old.factual(q) or (old.EVENT.search(q) and re.search('实际|究竟|本人|本次|这份|本案|具体',q) and old.FACT.search(last))
 if private:
  dates=set(datepat.findall(q))
  if len(dates)>1 and re.search('称|说法|不明|矛盾|冲突|另载',q):return 'conflict'
  if len(dates)==1 and re.search('经核验|凭证载明|回执载明|签收单显示',q):return None
  return 'private'
 return None
def guard(q,row,ev,low=False):
 p=row['prediction'];rule=block(q)
 if rule is None and low:rule='low_support'
 if not rule and ev:
  vis=[d for d in ev if d['chunk_id'] in row['visible']]
  matches_=[d for d in vis if key(d['name'])==citation(p) and matches(d)]
  if p!='资料不足' and (not citation(p) or len(matches_)!=1 or len({sha(d['body']) for d in vis if key(d['name'])==citation(p)})>1):rule='unsupported'
 if not rule and datepat.search(p) and not set(datepat.findall(p))<=set(datepat.findall(q)):rule='date'
 return ('资料不足' if rule else p),rule
@lru_cache
def ranker():
 obj=read('indexes/D2.model.json')
 return obj['folds'][-1]['models'],{tuple(a):v for a,v in obj['prior']},obj['cal']
def live(qs,encoder=None,seeds=()):
 start=time.monotonic();idx=index();models,prior,cal=ranker()
 encoder=encoder or Encoder();setup_s=sync()-start
 result=[]
 for j in range(0,len(qs),8):
  begin=sync();batch=qs[j:j+8]
  vectors=encoder.encode(batch)
  a=[]
  for q,v in zip(batch,retrieve(idx,batch,vectors),strict=True):
   r=rank(v,feature(q,v,docs()),idx[3],models,prior)
   a.append(dict(**r,prob=confidence(r,cal),query=sha(q)))
  for seed in seeds:
   from adapt import live_query
   live_query(batch,vectors,idx,a,seed)
  elapsed=sync()-begin
  for r in a:r.update(index_s=setup_s,retrieval_s=elapsed/len(batch))
  result+=a
 return result
def engine(t,m,pool,lists,method='set',budget='3',mode='prob',batch=4,perm=0,trace=False):
 assert budget in ['0','1','3','8','retry','equal8']
 cal=ranker()[2];ds=docs()
 prob='prob'
 if method.startswith('query'):
  sid=method[5:];cal=read(f'indexes/query_{sid}/cal.json');prob+=sid
 def items(i,k):
  r=pool[i];q=r['question']
  if k==0:return r['id'],q,[]
  record=lists[i]
  assert record.get('query',sha(q))==sha(q)
  order=record[method][:k]
  if perm==1:order=order[::-1]
  elif perm==2:order=order[1:]+order[:1]
  return r['id'],q,[ds[j] for j in order]
 k=3 if budget in ('retry','equal8') else int(budget)
 initial=[items(i,k) for i in range(len(pool))]
 if budget=='equal8':
  # Separate control. Replay exactly the calls triggered in the logged adaptive run.
  raise ValueError('use matched_control with the adaptive receipt')
 outputs=predict(t,m,initial,batch=batch,mode=mode if k else 'free',trace=trace)
 final=outputs.copy();requests=initial.copy();need=[]
 if budget=='retry':
  for i,o in enumerate(outputs):
   if lists[i][prob]<cal['retry'] or o['prediction'] in ('','资料不足'):
    need.append(i);requests[i]=items(i,8)
  for i,r in zip(need,predict(t,m,[requests[i] for i in need],batch=batch,mode=mode,trace=trace),strict=True):final[i]=r
 result=[]
 for i,(r,(_,q,ev)) in enumerate(zip(final,requests,strict=True)):
  first=outputs[i] if i in need else None
  low=budget=='retry' and lists[i][prob]<cal['abstain']
  answer,rule=guard(q,r,ev,low)
  item=dict(**r,system=answer,rule=rule,query=sha(q),calls=1+int(bool(first)),initial=first,route=method+'-'+budget,mode=mode if k else 'free',total_tokens=r['tokens']+r['output_tokens'],generation_s=r['seconds'])
  if first:
   item['total_tokens']+=first['tokens']+first['output_tokens'];item['generation_s']+=first['seconds']
  result.append(item)
 return result

def matched_control(t,m,pool,lists,adaptive,method='set',mode='prob',batch=4):
 # Eight first for all. On exactly the paired cases, verify the top three independently.
 # Keep the full-context prediction; report the verifier's flips and cost separately.
 out=engine(t,m,pool,lists,method,'8',mode,batch)
 ix=[i for i,r in enumerate(adaptive) if r['calls']==2]
 check=engine(t,m,[pool[i] for i in ix],[lists[i] for i in ix],method,'3',mode,batch)
 for i,x in zip(ix,check,strict=True):
  out[i]['calls']=2;out[i]['total_tokens']+=x['total_tokens'];out[i]['generation_s']+=x['generation_s']
  out[i]['agreement']=x['prediction']==out[i]['prediction']
  out[i]['verification']=x
 for x,y in zip(out,adaptive,strict=True):
  assert x['id']==y['id'] and x['calls']==y['calls']
  x['route']=method+'-equal8'
 return out
