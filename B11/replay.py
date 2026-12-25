"""Python 3.11+, no model access needed. Each column is the same anonymized question."""
import csv,statistics,random
from pathlib import Path
data={}
for r in csv.DictReader(Path(__file__).with_name('binary_hits.csv').open()):
 k=(r['size'],r['method'],int(r['seed']))
 assert k not in data and len(r['hits'])==150 and set(r['hits'])=={'0','1'}
 data[k]=list(map(int,r['hits']))
for s in ['0.8B','4B','27B']:
 print(s,'A B M C D E F',*[sum(data[s,k,7]) for k in 'ABMCDEF'])
for k in 'CDE':
 print('4B',k,[sum(data['4B',k,i]) for i in (7,17,42)])
for suffix in ['closed','upgraded']:
 a=data['27B','27B_base_'+suffix,7]
 b=[data['27B','27B_clean_'+suffix,i] for i in [7,42,2026]]
 d=[statistics.mean(x)-y for x,y in zip(zip(*b),a)]
 rng=random.Random(7)
 scores=sorted(100*statistics.mean(rng.choices(d,k=150)) for _ in range(10000))
 print(suffix,sum(a),[sum(x) for x in b],'delta %.2f pp, paired percentile interval [%.2f, %.2f]'%(100*statistics.mean(d),scores[250],scores[9749]))
