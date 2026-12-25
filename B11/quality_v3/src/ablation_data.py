from validate3 import Validator
from tasks3 import *
import adapt
class QueryDataset(Dataset):
 def __init__(self,t,arm,seed):
  arm,remove=arm.split('-')
  assert remove in ('nosafe','noset','nohard','noground','noleco','nogeneral','noshuffle')
  assert not (arm=='querymix' and remove=='nohard')
  super().__init__(t,'full',seed)
  self.arm=remove
  self.alt=arm;self.items=[];self.ranked=adapt.order(seed)
  for x in self.pool:
   ev=[self.ds[j] for j in self.ranked[x['id']][:8]]
   _,meta=build(t,x['question'],ev,True)
   ev=ev[:len(meta['visible'])]
   g={key(a['name']) for a in x['gold_keys']}
   if len(ev)>=3 and any(key(d['name']) in g for d in ev):self.items.append((x,ev))
  if arm=='queryplain':return
  assert arm=='querymix'
  self.extra=[]
  # Deduplicate before sampling. Counterfactual dates share each evidence slate.
  safe={r['question_hash']:r for r in rows('data/safety0.jsonl')}
  self.safety=[];self.mix=[]
  for j,x in enumerate(safe.values()):
   pre=build(t,x['question'],[])[0]
   self.safety.append(record(t,x,'safety',pre,x['answer']))
   if x['answer']=='资料不足':
    ev=self.items[j][1][:3]
    pre,meta=build(t,x['question'],ev,True)
    self.safety.append(record(t,x,'private',pre,'0',[0],len(meta['visible']),'set'))
  for x,ev in self.items:
   g={key(a['name']) for a in x['gold_keys']}
   if any(key(d['name']) in g for d in ev[:3]):ev=ev[:3]
   self.mix.append((x,ev))
  self.items=self.mix
 def epoch(self,e):
  out=super().epoch(e)
  if self.alt=='queryplain':return out
  for i,r in enumerate(out):
   if r['task']=='choice' and int(sha(str(e)+r['id']),16)%3==0:
    x=self.by[r['id']]
    ev=[self.ds[j] for j in self.ranked[x['id']][:r['k']]]
    g={key(a['name']) for a in x['gold_keys']}
    labels=[cite(d['name']) for d in ev if key(d['name']) in g]
    if self.arm!='noshuffle':random.Random(sha(str(self.seed)+str(e)+r['id'])).shuffle(ev)
    pre,meta=build(self.t,x['question'],ev)
    assert len(meta['visible'])==len(ev)
    out[i]=record(self.t,x,'free_evidence',pre,labels[e%len(labels)])
  return out
class QueryValidator(Validator):
 def __init__(self,t,seed):
  super().__init__(t);z=adapt.order(seed)
  self.items=[(x['id'],x['question'],[docs()[j] for j in z[x['id']][:3]]) for x in self.pool]
