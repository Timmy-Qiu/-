from common import *
from eval_citation import citation
from transformers import AutoTokenizer
ban=read('manifests/isolation.json')['ban']
laws={citation('《'+r['title']+'》'+r['article']):r for r in rows('data/cpt.jsonl')}
assert len(laws)==40286
ts=[AutoTokenizer.from_pretrained(model(s)) for s in scales]
assert len({(chat(t,'回环'),t.eos_token_id,digest(model(s)/'tokenizer.json')) for t,s in zip(ts,scales)})==1
t=ts[0]
v3={r['id'] for r in rows(D/'mix.jsonl')}
pool={r['id']:r for r in read('../rag_v5/data/audit/split.json') if r['split']=='train'}
audit=[];counts=collections.Counter();samples=collections.defaultdict(list)
suffix='\n请只输出最相关的一个引用，格式为《法名》第X条。'
def process(x,arm):
 old='messages' in x
 q=x['messages'][1]['content'] if old else x['question']
 reason='keep';gold=x.get('gold') or []
 if x['id'] in ban:reason='overlap'
 elif x['source']!='stard':reason='review_other_task'
 elif old and x['id'] not in v3:reason='outside_v3'
 elif redact(q)!=q or re.search(r'@|<\||[0-9]{10,}|[�]',q):reason='privacy_noise'
 else:
  candidates=[cite(n) for n in gold if citation(cite(n)) in laws]
  a=x['messages'][2]['content'] if old else next(iter(candidates),'')
  k=citation(a)
  if not k or k not in laws or k not in [citation(n) for n in candidates]:reason='review_alignment'
  elif not q.strip():reason='empty'
 meta=dict(id=x['id'],source=x['source'],source_id=x.get('source_id',x['id']),group_id=x['group_id'],raw_sha=sha(js(x)),reason=reason,arm=arm,version=x.get('version','STARD'),human_review=False)
 audit.append(meta);counts[arm+'/'+reason]+=1
 bucket=(arm,x['source'],reason,len(q)//512)
 if len(samples[bucket])<30:samples[bucket].append(x['id'])
 if reason!='keep':return
 prompt=q if old else '问题：'+q+suffix
 b=ids(t,chat(t,prompt));y=ids(t,a)+[t.eos_token_id]
 assert len(y)>1 and len(b+y)<=2048 and all(tok.decode(y[:-1])==a for tok in ts)
 counts[arm+'/targets']+=len(y)
 return dict(meta,ids=b+y,labels=[-100]*len(b)+y,gold=gold,law_id=laws[k]['id'],law_version=laws[k]['version'],article=laws[k]['article'],question=q,answer=a,fold=int(sha(meta['group_id']),16)%5)
for arm,rr in [('old',rows(S/'train_sft.jsonl')),('clean',pool.values())]:
 out=[p for x in rr if (p:=process(x,arm))]
 assert len(set(x['group_id'] for x in out))==len(out)
 lines('data/'+arm+'.jsonl',out)
lines('manifests/sft.jsonl',audit)
save('manifests/sample.json',{str(k):v for k,v in samples.items()})
save('results/sft.json',counts)
print(counts)
