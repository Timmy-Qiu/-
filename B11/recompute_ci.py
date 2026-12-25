"""Replay both stratified bootstrap designs. Requires NumPy."""
import numpy as np
from verify import ROOT, M, V, read, table, panel

strata=read(ROOT/'evaluation/resampling.json')
for key,n in [('main',150),('round3',54)]:
    assert sorted(sum(strata[key],[]))==list(range(n))
cases=panel(ROOT/'binary_hits.csv','size method seed',150)
rng=np.random.default_rng(7)
ix=np.concatenate([np.concatenate([rng.choice(v,(250,len(v)),replace=True) for v in strata['main']],axis=1) for _ in range(40)])
for row in table(M/'paired.csv'):
    if row['primary']!='True':continue
    a,b=row['contrast'].split('-')
    delta=np.array(cases[row['scale'],a,'7'])-cases[row['scale'],b,'7']
    ci=np.quantile(delta[ix].mean(1)*100,[.025/6,1-.025/6])
    assert np.allclose(ci,list(map(float,[row['bonferroni_lo'],row['bonferroni_hi']])))
    print(row['scale'],row['contrast'],ci.round(3))
rng=np.random.default_rng(7)
ix=np.concatenate([rng.choice(v,(10000,len(v)),replace=True) for v in strata['round3']],axis=1)
def check(a,b,row):
    d=(np.array(a)-np.array(b)).mean(0)
    for key,alpha in [('ci95',.025),('ci975',.0125)]:
        ci=np.quantile(d[ix].mean(1)*100,[alpha,1-alpha])
        assert np.allclose(ci,row[key]),(ci,row[key])
q=panel(V/'quality_vectors.csv','arm seed track mode',54)
import json
for r in table(V/'contrasts.csv'):
    a,b=[[q[arm,s,r['track'],r['mode']] for s in r['seeds'].split()] for arm in [r['a'],r['b']]]
    check(a,b,{k:json.loads(r[k]) for k in ('ci95','ci975')})
tm=panel(V/'time_vectors.csv','arm seed at track',54)
for name,row in read(V/'time_paired_internal.json').items():
    track,comparison=name.split('_')
    a,b=[[tm[arm,s,'end',track] for s in ['7','42','2026']] for arm in comparison.split('-')]
    check(a,b,row)
print('PASS: 10,000 draws for each main and internal comparison.')
