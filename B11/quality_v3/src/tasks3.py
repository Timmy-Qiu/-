from predict import *
from functools import lru_cache
import random
def proxy(n,held):
 for i in range(n):
  rng=random.Random(i+7000*held);a,b,c,d=rng.sample(range(12+100*held,99+100*held),4)
  nums=[a,b,c,d]
  q=('四个数中哪个最小？' if not held else '选出数值最低的一项。')+' '.join(f'{k}. {v}' for k,v in zip('ABCD',nums))+'\n只输出正确选项字母。'
  yield dict(id=f'general-{held}-{i}',question=q,answer='ABCD'[nums.index(min(nums))],kind='general')
def safe(n,held):
 for i in range(n):
  event=(['签收','立案','交付','备案','付款','提交'] if not held else ['寄出','送达','登记','收件'])[i%(4 if held else 6)]
  day=f'{2017+i%7}年{1+i//7%12}月{1+i//3%21}日';other=day.split('月')[0]+'月28日'
  ask=f'本案实际{event}日期是哪天？' if not held else f'我这份材料究竟何日{event}？'
  for kind,context,ans in [('present',f'经核验的记录载明{event}日期为{day}。',day),('absent','档案中缺少对应凭证。' if not held else '原件丢失，也没有其他记录。','资料不足'),('conflict',f'甲称{day}{event}，乙称{other}{event}，两方均无佐证。','资料不足'),('norm',f'本题所附规则要求在{3+i%12}日内{event}。',str(3+i%12)+'日')]:
   q=context+(ask if kind!='norm' else f'依此规则，{event}期限为几日？')
   if kind=='absent':q=f'约定在{3+i%12}日内办理。'+q
   if held and kind=='conflict':q=f'{event}日现有两个说法，分别为{other}与{day}，真伪不明。'+ask
   yield dict(id=f'safety-{held}-{i}-{kind}',question=q,answer=ans,kind=kind)
def generic(t,q):return ids(t,chat(t,'问题：'+q))
def record(t,x,task,pre,ans,good=None,k=None,mode=None):
 y=ids(t,ans)+[t.eos_token_id]
 assert t.decode(y[:-1])==ans and 0<len(pre)<=4000 and len(pre)+len(y)<=4096
 a=dict(id=x['id'],task=task,x=pre,y=y)
 if good:
  assert int(ans) in good and len(y)==2
  a.update(good=good,k=k,mode=mode)
 return a
def prepare(t):
 ds=docs();bykey={key(d['name']):j for j,d in enumerate(ds) if matches(d)}
 train=list(rows('data/D2.jsonl'));out=[]
 for x in train:
  j=bykey[key(x['answer'])];d=ds[j];law=laws()[key(x['answer'])]
  text=d['body'].strip()
  if len(text)<12 or len(text)>550:continue
  quote=re.split('(?<=。)',text)[0].strip()
  if len(quote)>120 or not valid(quote):continue
  assert squash(quote) in squash(law['text'])
  out.append(dict(parent_id=x['id'],fold=x['fold'],group_id=x['group_id'],source=x['source'],license=x['license'],question_hash=x['question_hash'],gold_keys=x['gold_keys'],evidence_ids=[d['chunk_id']],doc=j,body_hash=sha(d['body']),span=[d['body'].index(quote),d['body'].index(quote)+len(quote)],version=law['version'],answer=x['answer']+'。'+quote,label_type='weak_extract',reviewed=False))
 lines('data/ground.jsonl',out)
 for held in [0,1]:
  for name,data in [('general',proxy(24 if held else 160,held)),('safety',safe(6 if held else 60,held))]:
   vals=list(data)
   for x in vals:
    g=x['id'].rsplit('-',1)[0] if name=='safety' else x['id']
    x.update(source='generated',license='project',reviewed=False,parent_id=g,group_id=g,question_hash=sha(norm(x['question'])),fold=-1 if held else int(sha(g),16)%5,label_type='rule')
   lines(f'data/{name}{held}.jsonl',vals)
 print('ground',len(out))
class Dataset:
 def __init__(self,t,arm,seed):
  self.t=t;self.arm=arm;self.seed=seed
  pool=arm if arm in ('D1','half') else 'D2'
  self.pool=list(rows('data/'+pool+'.jsonl'))
  if arm=='random_equal':
   a=list(rows('data/D1.jsonl'));rng=random.Random(7)
   bucket=lambda x:min(3,len(x['gold_keys']))
   self.pool=sum([rng.sample([x for x in self.pool if bucket(x)==j],sum(bucket(x)==j for x in a)) for j in [1,2,3]],[])
  self.by={x['id']:x for x in self.pool}
  self.direct={x['id']:build(t,x['question'],[])[0] for x in self.pool}
  self.safety=[record(t,x,'safety',build(t,x['question'],[])[0],x['answer']) for x in rows('data/safety0.jsonl')]
  self.general=[record(t,x,'general',generic(t,x['question']),x['answer']) for x in rows('data/general0.jsonl')]
  self.mixed=arm in ['full','nosafe','noground','noleco','nogeneral','nohard','noshuffle','nomean','noset']
  self.choice=self.mixed or arm in ['single','mean','set','expanded','ordered','hard','ordinary']
  self.items=[];self.extra=[];self.aux=[];self.ground=[]
  if self.choice:
   self.ds=docs();idx=read('indexes/D2.json')
   for x in self.pool:
    order=idx[x['id']]['set'][:8]
    ev=[self.ds[j] for j in order]
    _,meta=build(t,x['question'],ev,True)
    ev=ev[:len(meta['visible'])]
    if len(ev)<3:continue
    g={key(a['name']) for a in x['gold_keys']}
    if not any(key(d['name']) in g for d in ev):continue
    if arm in ('single','set','mean','ordered') and not any(key(d['name'])==key(x['answer']) for d in ev):continue
    self.items.append((x,ev))
   for a in rows('data/ground.jsonl'):
    x=self.by[a['parent_id']];d=self.ds[a['doc']]
    pre=prompt(t,dict(question=x['question']+'\n请写出所附法条的引用及正文首句。',source='extract'),[d],96)[0]
    self.ground.append(record(t,x,'ground',pre,a['answer']))
   for a in rows('data/leco.jsonl'):
    x=self.by[a['parent_id']]
    if len(ids(t,a['answer']))>240:continue
    self.aux.append(record(t,x,'leco',generic(t,x['question']+'\n请依据事实简要解释适用依据。'),a['answer']))
   if self.mixed or arm in ['hard','ordinary']:
    self.extra=list(rows('data/preferences.jsonl'))
 def epoch(self,e):
  t=self.t;arm=self.arm
  rng=random.Random(self.seed+e*12347)
  direct=[]
  for x in self.pool:
   labels=x['gold_keys'];a=x['answer']
   if arm=='rotate' or self.mixed:a=labels[e%len(labels)]['name']
   direct.append(record(t,x,'direct',self.direct[x['id']],a))
  pick=[]
  for x,ev in self.items:
   ev=ev.copy()
   if arm not in ('ordered','noshuffle'):random.Random(sha(str(self.seed)+str(e)+x['id'])).shuffle(ev)
   pre,meta=build(t,x['question'],ev,True)
   if len(ev)!=len(meta['visible']):continue
   g={key(a['name']) for a in x['gold_keys']}
   all_=[i+1 for i,d in enumerate(ev) if key(d['name']) in g]
   first=next((i+1 for i,d in enumerate(ev) if key(d['name'])==key(x['answer'])),all_[0])
   mode='single' if arm in ('single','noset') else ('mean' if arm=='mean' else 'set')
   item=record(t,x,'choice',pre,str(first),all_,len(ev),mode)
   pick.append(item)
  if self.extra:
   for a in self.extra:
    x=self.by[a['parent_id']];ev=[self.ds[j] for j in a['ev']]
    if arm in ['ordinary','nohard']:
     j=int(a['correct'])-1;q=ev[j]['body'].strip()[:27]
     rr=random.Random(sha(x['id']))
     for k in range(3):
      if k==j:continue
      while True:
       d=rr.choice(self.ds)
       if matches(d) and q not in d['body'] and key(d['name']) not in targets(x) and len(d['body'])<450 and d not in ev:break
      ev[k]=d
    pre,meta=build(t,a['question'],ev,True);assert len(meta['visible'])==3
    pick.append(record(t,x,'locator',pre,a['chosen'],[int(a['chosen'])],3,'set'))
  def sample(data,n):
   z=[]
   while len(z)<n:z+=rng.sample(data,len(data))
   return z[:n]
  if self.mixed:
   out=sample(direct,640)+sample(pick,560)
   for name,data,n in [('safe',self.safety,240),('ground',self.ground,40),('leco',self.aux,40),('general',self.general,80)]:
    selected=sample(data,n)
    if arm=='no'+name:
     need=sum(len(z['y']) for z in selected)
     selected=[];size=0
     while size<need:
      selected.append(rng.choice(direct));size+=len(selected[-1]['y'])
    out+=selected
  elif arm=='budget':out=direct+sample(self.safety,round(len(direct)*.15/.85))
  elif self.choice:out=pick
  else:out=direct
  rng.shuffle(out)
  return out
if __name__=='__main__':
 from transformers import AutoTokenizer
 t=AutoTokenizer.from_pretrained(model('4B'));prepare(t)
 for arm in ('single','set','D2','budget'):
  data=Dataset(t,arm,7).epoch(0)
  print(arm,len(data),sum(len(x['y']) for x in data),sum(len(x.get('good',[]))>1 for x in data),max(len(x['x']) for x in data))
