from query_adapter import *
from time import monotonic
start=monotonic()
pool=list(rows('data/D2.jsonl'));N=len(pool);all_=pool+val()
ds=docs();keys=[key(d['name']) for d in ds]
loc={keys[j]:j for j,d in enumerate(ds) if matches(d)}
allowed=np.array(sorted(loc.values()));raw=read('indexes/D2.json')
mat=load_vectors().astype('f');X=np.stack([np.load(path(x['question'])) for x in all_]).astype('f')
candidates=[];y=[]
for x in pool:
 g={loc[key(k['name'])] for k in x['gold_keys']}
 a=list(dict.fromkeys(sorted(g)+raw[x['id']]['dense']))[:64]
 candidates.append(a);y.append([j in g for j in a])
D=torch.from_numpy(mat[candidates]);Y=torch.tensor(y)
M=mat[allowed].T.copy();base=X@M
def metrics3(out,data):
 y=np.array([[keys[j] in targets(x) for j in out[x['id']]] for x in data])
 return dict(n=len(y),r100=float((y.sum(1)/[len(targets(x)) for x in data]).mean()),**{'h'+str(k):int(y[:,:k].any(1).sum()) for k in [1,3,8,100]})
summary={};coeff=[0,.5,1,1.5,2]
for seed in [7,42,2026]:
 folder=Path('indexes')/f'query_{seed}';folder.mkdir(exist_ok=True)
 delta=np.empty_like(X);summary[str(seed)]={}
 for fold in [0,1,2,3,4,-1]:
  train=[i for i in range(N) if pool[i]['fold']!=fold]
  pred=[i for i in range(N) if pool[i]['fold']==fold] if fold>=0 else list(range(N,len(all_)))
  assert not set(train)&set(pred)
  file=folder/f'{fold}.npz'
  if seed==7:
   z=np.load('indexes/query'+str(fold)+'.npz');A=z['A'];B=z['B']
  else:
   A,B,h=fit(torch.from_numpy(X),D,Y,train,seed);print(seed,fold,h[-1])
  np.savez(file,A=A,B=B)
  delta[pred]=X[pred]@A@B
 diff=delta@M
 for c in coeff:
  result={}
  for i,z in enumerate(base+c*diff):
   j=np.argpartition(-z,100)[:100]
   result[all_[i]['id']]=allowed[j[np.lexsort((j,-z[j]))]].tolist()
  summary[str(seed)][str(c)]=metrics3(result,pool)
  save(folder/f'{c}.json',js(result))
  print(seed,c,summary[str(seed)][str(c)],monotonic()-start)
def objective(c):
 return tuple(sum(s[str(c)][m] for s in summary.values()) for m in ['h3','h1','r100'])+(-c,)
best=max(coeff,key=objective)
selected={}
for seed in [7,42,2026]:
 selected[str(seed)]=metrics3(read(f'indexes/query_{seed}/{best}.json'),val())
save('results/query_sweep.json',dict(oof=summary,selected=best,validation=selected,wall=monotonic()-start))
print(best,selected)
