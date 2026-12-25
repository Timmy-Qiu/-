from stress3 import *
from transformers import AutoTokenizer
tok=AutoTokenizer.from_pretrained(model('4B'))
stats=collections.Counter()
for kind,u,q,ds,goal,meta in cases(7):
 z,r=build(tok,q,ds,True)
 assert len(z)<=4000 and not r['partial']
 if kind=='overlength':assert r['truncated']
 if kind in ['conflict','private']:assert block(q)
 if kind in ['expired','version_conflict','missing_field']:
  fake=dict(prediction=cite(ds[0]['name']),visible=r['visible'])
  assert guard(q,fake,ds)[0]=='资料不足'
 stats[kind]+=1
print(stats)
