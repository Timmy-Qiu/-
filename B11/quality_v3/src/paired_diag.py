from paired3 import *
for d in sorted(Path('results/diagnostic').iterdir()):
 if not (d/'done.json').exists():continue
 info=read(d/'done.json');stats=info['stats']
 paired={}
 for a,b in [('query7_3_prob_4_0','set_3_prob_4_0'),('query7_retry_prob_4_0','query7_equal8_prob_4_0'),('query7_retry_prob_4_0','query7_1_prob_4_0'),('query7_3_prob_4_0','query7_3_free_4_0')]:
  if a not in stats or b not in stats:continue
  v=val();pair=[list(rows(d/(k+'.jsonl'))) for k in (a,b)]
  if 'equal8' in b:assert all(x['calls']==y['calls'] for x,y in zip(*pair,strict=True))
  for field in ['prediction','system']:
   scores=[{x['id']:int(citation(x[field]) in targets(y)) for x,y in zip(rr,v,strict=True) if x['id']==y['id']} for rr in pair]
   result=boot(v,[scores[0]],[scores[1]])
   paired[a+' vs '+b+' '+field]=result
   if field=='system':print(d.name,a,b,result['a']['counts'],result['b']['counts'],result['ci95'])
 save(d/'paired.json',paired)
