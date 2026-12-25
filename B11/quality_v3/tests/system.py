from system3 import *
for r in rows('data/safety1.jsonl'):
 b=block(r['question'])
 if bool(b)!=(r['answer']=='资料不足'):print('mismatch',r['id'],b)
verified=next(x for x in docs() if matches(x))
row=dict(prediction=cite(verified['name']),visible=[verified['chunk_id']])
assert guard('适用哪条？',row,[verified])[1] is None
assert guard('适用哪条？',row,[verified,dict(verified,body='与材料冲突')])[1]=='unsupported'
assert guard('实际何日送达？',row,[])[1]=='private'
assert guard('规则如何？',row,[],True)[1]=='low_support'
print('OK')
