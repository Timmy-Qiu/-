from objectives import *
pools=[]
for n in ['D1','half','D2']:
 pool=list(rows('data/'+n+'.jsonl'))
 ids_={x['id'] for x in pool};pools.append(ids_);ix=read('indexes/'+n+'.json')
 assert set(ix)==ids_|{x['id'] for x in val()}
 seen=set()
 for x in read('indexes/'+n+'.model.json')['folds']:
  if x['fold']<0:continue
  assert set(x['train'])==ids_-set(x['predict']) and not seen.intersection(x['predict'])
  seen.update(x['predict'])
  assert set(x['predict'])=={r['id'] for r in pool if r['fold']==x['fold']}
 assert seen==ids_
assert pools[0]<pools[1]<pools[2]
ds=docs()
for p in rows('data/ground.jsonl'):
 d=ds[p['doc']];a,b=p['span']
 assert d['chunk_id']==p['evidence_ids'][0] and p['body_hash']==sha(d['body']) and matches(d) and p['answer']==cite(d['name'])+'。'+d['body'][a:b]
a,b=[Path('checkpoints/4B_'+k+'_7_r8') for k in ['single','set']]
assert read(a/'config.json')['start']==read(b/'config.json')['start']
for p in [a,b]:
 f=read(p/'first.json')
 assert max(f['delta'].values())>0 and max(f['grad'].values())>0
 print(p,read(p/'config.json')['params'],max(f['grad'].values()),max(f['delta'].values()))
x,y=[list(rows(p/'order0.jsonl')) for p in [a,b]]
assert len(x)==len(y)==531
for l,r in zip(x,y):
 assert l|dict(mode='set')==r
print('paired',len(x),sum(len(r['correct'])>1 for r in y))
for mode in ['single','set','mean']:
 z=torch.tensor([1.,2.,3.,4.],requires_grad=True)
 l=setloss(z,dict(good=[1,3],first=1,k=3,mode=mode,task='choice'));l.backward()
 if mode=='single':assert z.grad[3]==0
 if mode=='set':assert z.grad[1]<0 and z.grad[3]<0 and z.grad[2]>0
 print(mode,l.item(),z.grad.tolist())
print('OK')
