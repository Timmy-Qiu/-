from predict import *
from net import seed_all
import random
def make():
 ds=docs();bylaw=collections.defaultdict(list)
 for j,d in enumerate(ds):
  if matches(d):bylaw[key(d['name'])[0]].append(j)
 loc={key(ds[j]['name']):j for a in bylaw.values() for j in a}
 pool=list(rows('data/D2.jsonl'));rng=random.Random(7)
 for x in pool:
  a=loc[key(x['answer'])];body=ds[a]['body'].strip()
  if not 28<=len(body)<=450:continue
  quote=body[:27]
  choices=sorted((j for j in bylaw[key(x['answer'])[0]] if key(ds[j]['name']) not in targets(x) and quote not in ds[j]['body'] and len(ds[j]['body'])<450),key=lambda j:abs(a-j))
  if len(choices)<2:continue
  order=[a]+choices[:2];rng.shuffle(order)
  q='请定位下列法规原文的确切出处。原文片段为「'+quote+'」。'
  assert sum(quote in ds[j]['body'] for j in order)==1
  yield dict(parent_id=x['id'],group_id=x['group_id'],fold=x['fold'],question=q,ev=order,correct=order.index(a)+1,quote_hash=sha(quote),reviewed=False,label_type='exact_span',source='STARD/validated statute',license=x['license'])
if __name__=='__main__':
 samples=list(make());print('prepared',len(samples))
 t,m=setup('4B');ds=docs();seed_all(7)
 result=[];start=sync()
 for i in range(0,len(samples),4):
  batch=samples[i:i+4]
  rows_=predict(t,m,[(x['parent_id'],x['question'],[ds[j] for j in x['ev']]) for x in batch],mode='prob')
  for x,r in zip(batch,rows_,strict=True):
   assert len(r['visible'])==3
   probs=torch.tensor(r['probs'][1:4]).clamp_min(1.e-20)
   draw=(torch.multinomial(probs.pow(.5),2,replacement=False)+1).tolist()
   if x['correct'] in draw:
    result.append(dict(**x,chosen=str(x['correct']),rejected=str(next(k for k in draw if k!=x['correct'])),draw=draw,probs=r['probs'],prompt_hash=r['prompt_hash']))
  if i%40==0:print(i,len(result),sync()-start)
 lines('data/preferences.jsonl',result)
 save('manifests/preferences.json',dict(generated=len(samples),accepted=len(result),model='4B base',seconds=sync()-start,hash=digest('data/preferences.jsonl'),selection='conditional ID sampling without replacement, temperature 2'))
