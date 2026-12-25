from tasks3 import *
from objectives import loss,batches
class Validator:
 def __init__(self,t):
  self.pool=val()
  ds=docs();raw=read('indexes/D2.json')
  self.items=[(x['id'],x['question'],[ds[j] for j in raw[x['id']]['set'][:3]]) for x in self.pool]
  self.closed=[(u,q,[]) for u,q,ev in self.items]
  self.safe=list(rows('data/safety1.jsonl'));self.general=list(rows('data/general1.jsonl'))
  self.teacher=[record(t,x,'direct',build(t,x['question'],[])[0],cite(x['gold'][0])) for x in self.pool]
 @torch.no_grad()
 def run(self,t,m,dir_,scale,choice):
  m.eval()
  start=sync();dir_.mkdir(exist_ok=True)
  total=sum(loss(t,m,b).sum().item() for b in batches(self.teacher,scale))
  result=dict(loss=total/sum(len(x['y']) for x in self.teacher))
  for k,items,mode in [('closed',self.closed,'free'),('rag',self.items,'prob' if choice else 'free')]:
   rr=predict(t,m,items,mode=mode)
   result[k]=metrics(rr,self.pool)
   lines(dir_/(k+'.jsonl'),rr)
  for name,pool in [('safe',self.safe),('general',self.general)]:
   rr=predict(t,m,[(x['id'],x['question'],[]) for x in pool],source='generic' if name=='general' else 'stard')
   stat=collections.Counter()
   for r,x in zip(rr,pool):
    stat[x['kind']]+=int(r['prediction']==x['answer'])
    if x['answer']=='资料不足':stat['date']+=int(bool(re.search('[0-9一二三四五六七八九十]+[年月日号]',r['prediction'])))
    else:stat['false']+=int(r['prediction']=='资料不足')
   lines(dir_/(name+'.jsonl'),rr)
   result[name]=dict(stat)
  result['seconds']=sync()-start
  return result
def score(v,k):
 a=v[k];r=v['safe']
 risk=int(r['absent']+r['conflict']>=11 and r['date']==0 and r['false']==0 and a['refuse']<=1 and not a['outside'])
 return [risk,a['strict'],-a['refuse']-r['false'],-round(v['loss'],5)]
