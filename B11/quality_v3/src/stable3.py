"""Encode with fixed left padding, repeat the last item in a short tail batch."""
from embed import *
class FixedEncoder(Encoder):
 @torch.inference_mode()
 def encode(self,qs):
  assert 1<=len(qs)<=8
  inp=['Instruct: Given a legal question, retrieve applicable Chinese statutes that directly answer the question\nQuery:'+q for q in qs]
  toks=self.t(inp,padding=False,truncation=True,max_length=512)['input_ids']
  outputs=[None]*len(toks)
  for width in [64,128,256,512]:
   loc=[j for j,a in enumerate(toks) if len(a)<=width and outputs[j] is None]
   if not loc:continue
   samples=[dict(input_ids=toks[j]) for j in loc+[loc[-1]]*(8-len(loc))]
   x=self.t.pad(samples,padding='max_length',max_length=width,return_tensors='pt').to('cuda')
   vectors=F.normalize(self.m(**x,use_cache=False).last_hidden_state[:,-1].float()).half().cpu().numpy()
   for i,j in enumerate(loc):outputs[j]=vectors[i]
  return np.stack(outputs)
