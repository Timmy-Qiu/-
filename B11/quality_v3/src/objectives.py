from core3 import *
def forward(t,m,items):
 a=max(len(r['x']) for r in items);b=max(len(r['y']) for r in items)
 xx=[];mm=[];yy=[]
 for r in items:
  x=r['x'];y=r['y'];l=a-len(x);u=b-len(y)
  xx.append([t.pad_token_id]*l+x+y+[t.pad_token_id]*u)
  mm.append([0]*l+[1]*(len(x)+len(y))+[0]*u);yy.append(y+[-100]*u)
 def gpu(a):return torch.tensor(a,device='cuda')
 with torch.autocast('cuda',torch.bfloat16):
  z=m(input_ids=gpu(xx),attention_mask=gpu(mm),use_cache=False,logits_to_keep=b+1).logits[:,:-1].float()
 return z,gpu(yy)
def nll(z,y):
 return F.cross_entropy(z.flatten(0,1),y.flatten(),reduction='none').reshape_as(y)
def setloss(logits,r):
 u=logits[:r['k']+1]
 pos=torch.tensor(r['good'],device=u.device)
 mask=torch.zeros_like(u,dtype=torch.bool);mask[pos]=True
 # Distractors in naturally retrieved lists are unlabeled. Lower their mass.
 w=torch.where(mask,0.,math.log(.3)) if r['task']=='choice' else torch.zeros_like(u)
 if r['mode']=='single':
  w=w.masked_fill(mask,-torch.inf);w[r['first']]=0
  return torch.logsumexp(u+w,0)-u[r['first']]
 if r['mode']=='mean':return torch.logsumexp(u+w,0)-u[pos].mean()
 return torch.logsumexp(u+w,0)-torch.logsumexp(u[pos],0)
def loss(t,m,items):
 ids_=[ids(t,str(j))[0] for j in range(9)]
 z,y=forward(t,m,items)
 result=nll(z,y)
 pieces=[]
 for i,r in enumerate(items):
  if 'good' in r:
   assert r['y'][0] in ids_
   out=setloss(z[i,0,ids_],dict(**r,first=ids_.index(r['y'][0])))
   # Constrain the first token to the number vocabulary without choosing a positive.
   syntax=torch.logsumexp(z[i,0],0)-torch.logsumexp(z[i,0,ids_[:r['k']+1]],0)
   pieces.append(out+syntax+result[i,1])
  else:pieces.append(result[i].sum())
 return torch.stack(pieces)
def batches(items,scale):
 a=sorted(items,key=lambda x:len(x['x'])+len(x['y']));i=0
 while i<len(a):
  n=8 if scale=='4B' else 4
  while n>1 and (max(len(x['x']) for x in a[i:i+n])+max(len(x['y']) for x in a[i:i+n]))*min(n,len(a)-i)>(4096 if scale=='4B' else 3200):n//=2
  yield a[i:i+n];i+=n
def train_step(t,m,scale,batch):
 m.train()
 counts=collections.Counter(x['task'] for x in batch)
 tok=collections.Counter()
 for x in batch:tok[x['task']]+=len(x['y'])
 total=0
 for group in batches(batch,scale):
  v=loss(t,m,group)
  weights=[counts[x['task']]/len(batch)/tok[x['task']] for x in group]
  l=(v*torch.tensor(weights,device='cuda')).sum()
  l.backward();total+=l.item()
 return dict(loss=total,counts=dict(counts),targets=dict(tok),inputs=sum(len(x['x']) for x in batch))
