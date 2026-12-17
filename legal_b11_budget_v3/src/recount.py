"""Aggregate-only reconstruction. No question texts, keys, answers or model outputs."""
import numpy as np,collections,csv
from pathlib import Path
def encode(v):
    return ' '.join(f'{k}={n}' for k,n in sorted(collections.Counter(np.rint(v).astype(int)).items()))
def decode(x):
    return np.concatenate([np.full(int(n),int(k),dtype=int) for k,n in [v.split('=') for v in x.split()]])
def distribution(seed,scope,key,contrast,metric,v,draws,strata):
    return dict(seed=seed,scope=scope,comparison=key,contrast=contrast,metric=metric,n=len(v),
                grouped_deltas='|'.join(encode(v[ix]) for ix in strata),bootstrap_sums=encode(draws*(len(v)/100)))
def verify(folder):
    def read(name):
        with (folder/(name+'.csv')).open() as f:return list(csv.DictReader(f))
    by={(r['seed'],scope,(r['scale'] if scope=='pair' else r['larger']+' vs '+r['smaller']),r['contrast'],r['metric']):r
        for scope,name in [('pair','paired'),('cross','scale_differences')] for r in read(name)}
    seen=set()
    for r in read('resample_counts'):
        key=tuple(r[k] for k in ('seed','scope','comparison','contrast','metric'));expected=by[key]
        assert key not in seen
        seen.add(key)
        v=np.concatenate([decode(t) for t in r['grouped_deltas'].split('|')])
        assert len(v)==int(r['n'])==int(expected['n'])
        draws=decode(r['bootstrap_sums'])*100/len(v)
        assert len(draws)==10000
        lo,hi,al,ah=np.quantile(draws,[.025,.975,.025/6,1-.025/6])
        required=dict(pp=v.mean()*100,lo95=lo,hi95=hi)
        if expected.get('bonferroni_lo',''):required.update(bonferroni_lo=al,bonferroni_hi=ah)
        for k,val in required.items():assert np.isclose(float(expected[k]),val,rtol=0,atol=1e-8),(key,k)
    assert seen==set(by)
    print('Paired effects and intervals reproduced:',len(seen))
    return len(seen)
if __name__=='__main__':
    import sys
    verify(Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).resolve().parents[2]/'report/test3_b11_budget/tables')
