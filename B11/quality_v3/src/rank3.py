from corpus3 import *
import numpy as np
from scipy.optimize import minimize
from scipy.special import softmax,logsumexp,expit
from sklearn.linear_model import LogisticRegression
def feature(q,r,ds):
 s=norm(q);t=set(s[i:i+2] for i in range(len(s)-1))
 attrs=[]
 for j in r['rrf']:
  d=ds[j];title=key(d['name'])[0];b=norm(d['body'])
  u=set(b[i:i+2] for i in range(len(b)-1))
  attrs.append([np.log(1+len(b)),len(u&t)/max(1,len(t)),float(title in s),float('解释' in title),len(set(s)&set(title))/max(1,len(set(title)))])
 f=np.array(r['features'])
 return np.column_stack((f,f[:,3]*f[:,4],attrs))
def fit(x,valid,first,mode,k):
 x=x[:,:k];valid=valid[:,:k];first=first[:,:k]
 mask=(first if mode=='single' else valid).any(1)
 x=x[mask];valid=valid[mask];first=first[mask]
 center=x.mean((0,1));scale=x.std((0,1)).clip(.01);x=(x-center)/scale
 target=first if mode=='single' else valid
 bias=np.where(valid,0.,np.log(.3))
 if mode=='single':bias[valid&~first]=-np.inf
 def fun(w):
  z=x@w+bias
  ref=np.where(target,z,-np.inf)
  pr=softmax(z,axis=1)
  if mode=='mean':
   alt=target/target.sum(1,keepdims=True);value=(alt*z).sum(1)
  else:alt=softmax(ref,axis=1);value=logsumexp(ref,axis=1)
  return (logsumexp(z,axis=1)-value).mean()+.005*(w@w),np.einsum('ijk,ij->k',x,pr-alt)/len(z)+.01*w
 w=minimize(fun,np.zeros(x.shape[-1]),jac=True,method='L-BFGS-B').x
 return dict(weights=(w/scale).tolist(),fit=len(x),k=k)
def rank(r,x,keys,models,prior):
 out={m:r[m] for m in ['rrf','dense','lex']}
 def reorder(s,k):return [r['rrf'][j] for j in np.argsort(-s[:k],kind='stable')]+r['rrf'][k:]
 for m,w in models.items():
  score=x@w['weights'];out[m]=reorder(score,w['k'])
  if m=='set':
   out['prior']=reorder(score+.15*np.log1p([prior.get(keys[j],0) for j in r['rrf']]),30)
   out['retain']=list(dict.fromkeys(r['rrf'][:1]+out[m]))
   top=np.argsort(-score[:30]);f=x[top[0]]
   out['confidence']=[float(score[top[0]]-score[top[1]]),float(score[top[0]]),*f[[0,1,5,7]].tolist()]
 return out
def calibrate(conf,y):
 a=np.array(conf);mu=a.mean(0);sd=a.std(0).clip(.001);a=(a-mu)/sd
 clf=LogisticRegression(C=.2).fit(a,y)
 return dict(weights=(clf.coef_[0]/sd).tolist(),bias=float(clf.intercept_[0]-mu@(clf.coef_[0]/sd)))
def confidence(r,cal):return float(expit(np.dot(r['confidence'],cal['weights'])+cal['bias']))
def summarize(pool,out,keys):
 result={}
 for m in ('dense','lex','rrf','single','mean','set','wide','prior','retain'):
  hit=np.array([[keys[j] in targets(x) for j in out[x['id']][m]] for x in pool])
  g=np.array([len(targets(x)) for x in pool])
  result[m]=dict(n=len(g),**{'h'+str(k):int(hit[:,:k].any(1).sum()) for k in [1,3,8,30,100]},r3=float((hit[:,:3].sum(1)/g).mean()),r100=float((hit.sum(1)/g).mean()),mrr10=float((hit[:,:10]/np.arange(1,11)).max(1).mean()))
 return result
if __name__=='__main__':
 ds=docs();keys=[key(d['name']) for d in ds]
 raw=read('indexes/strict.json')
 X={x['id']:feature(x['question'],raw[x['id']],ds) for x in list(rows('data/D2.jsonl'))+val()}
 for name in ['D2','D1','half']:
  pool=list(rows('data/'+name+'.jsonl'));out={};ledger=[]
  for fold in [0,1,2,3,4,-1]:
   train=[x for x in pool if x['fold']!=fold]
   test=[x for x in pool if x['fold']==fold] if fold>=0 else val()
   assert not {r['group_id'] for r in train}&{r['group_id'] for r in test}
   features=np.stack([X[r['id']] for r in train])
   gold=[{key(k['name']) for k in x['gold_keys']} for x in train]
   valid=np.array([[keys[j] in g for j in raw[x['id']]['rrf']] for x,g in zip(train,gold)])
   first=np.array([[keys[j]==key(x['answer']) for j in raw[x['id']]['rrf']] for x in train])
   assert not (first&~valid).any()
   prior=collections.Counter(k for gs in gold for k in gs)
   models={m:fit(features,valid,first,m if m!='wide' else 'set',100 if m=='wide' else 30) for m in ('single','mean','set','wide')}
   for x in test:
    u=x['id'];out[u]=rank(raw[u],X[u],keys,models,prior)
   ledger.append(dict(fold=fold,train=[x['id'] for x in train],predict=[x['id'] for x in test],models=models))
  conf=[out[x['id']]['confidence'] for x in pool]
  y=[bool(targets(x)&{keys[j] for j in out[x['id']]['set'][:3]}) for x in pool]
  cal=calibrate(conf,y)
  for r in out.values():r['prob']=confidence(r,cal)
  prob=np.array([out[x['id']]['prob'] for x in pool])
  curve=[dict(p=float(t),reject=int((prob<t).sum()),missed=int(((prob<t)&y).sum()),accepted_error=int(((prob>=t)&~np.array(y)).sum())) for t in sorted(prob)]
  cal.update(abstain=max(x['p'] for x in curve if x['reject']<=.02*len(pool)),retry=float(np.quantile(prob,.4)))
  save('indexes/'+name+'.json',js(out))
  save('indexes/'+name+'.model.json',dict(folds=ledger,prior=[[list(k),v] for k,v in prior.items()],cal=cal,curve=curve))
  summary=dict(oof=summarize(pool,out,keys),val=summarize(val(),out,keys))
  save('results/'+name+'_retrieval.json',summary);print(name,summary['oof']['set'],summary['val']['set'])
