"""Network-free reproduction from anonymous outcomes and resource logs. Python 3.11+."""
from pathlib import Path
import csv, hashlib, json, subprocess, sys, math
from statistics import mean

ROOT=Path(__file__).resolve().parent
M=ROOT/'results/main'
V=ROOT/'results/round3'

def read(path):
    return json.loads(path.read_text(encoding='utf8'))

def table(path):
    with path.open(encoding='utf8') as f:
        return list(csv.DictReader(f))

def panel(path,columns,n):
    output={}
    for r in table(path):
        key=tuple(r[c] for c in columns.split())
        assert key not in output
        assert len(r['hits'])==n and set(r['hits']) <= {'0','1'}
        output[key]=list(map(int,r['hits']))
    return output

def diff(a,b):
    return [x-y for x,y in zip(a,b,strict=True)]

def main():
    if not __debug__:raise RuntimeError('Run without -O')
    for row in (ROOT/'SHA256SUMS').read_text().splitlines():
        expected,path=row.split('  ',1)
        assert hashlib.sha256((ROOT/path).read_bytes()).hexdigest()==expected,path
    replay=subprocess.check_output([sys.executable,str(ROOT/'replay.py')],text=True)
    assert replay.strip()==(ROOT/'expected.txt').read_text().strip()
    print(replay.strip())
    split=read(ROOT/'evaluation/split.json')['splits']['test']
    assert len(set(split))==len(split)==150
    cases=panel(ROOT/'binary_hits.csv','size method seed',150)
    for r in table(M/'by_seed.csv'):
        assert sum(cases[r['scale'],r['method'],r['seed']])==int(r['stard_count'])
    stage=table(ROOT/'STAGE_RESULTS.csv')
    assert len(stage)==21 and len({(x['scale'],x['path']) for x in stage})==21
    assert sum(int(x['auto_unsupported_36']) for x in stage)==102
    aux=table(ROOT/'evaluation/auxiliary_hits.csv')
    assert len(aux)==len(stage)
    for x,y in zip(stage,aux,strict=True):
        assert (x['path'],x['scale'])==(y['path'],y['scale'])
        for name,key,n in [('cmmlu','cmmlu_300',300),('missing','refusal_36',36)]:
            assert len(y[name])==n and set(y[name])<={'0','1'} and y[name].count('1')==int(x[key])
    primary=[r for r in table(M/'paired.csv') if r['primary']=='True']
    assert len(primary)==6
    for x in primary:
        a,b=x['contrast'].split('-')
        delta=100*mean(diff(cases[x['scale'],a,'7'],cases[x['scale'],b,'7']))
        assert abs(delta-float(x['pp']))<1e-6
        assert float(x['bonferroni_lo'])<=0<=float(x['bonferroni_hi'])
    cost=[r for r in table(M/'chains.csv') if r['seed']=='7' and r['route'] in ('C','D','E')]
    assert len(cost)==9 and all(abs(float(r['effective_s'])-3600)<=72 for r in cost)
    vals=panel(V/'quality_vectors.csv','arm seed track mode',54)
    pairs=table(V/'contrasts.csv')
    for row in pairs:
        seeds=row['seeds'].split()
        a,b=[[vals[arm,s,row['track'],row['mode']] for s in seeds] for arm in (row['a'],row['b'])]
        assert list(map(sum,a))==json.loads(row['a_count'])
        assert list(map(sum,b))==json.loads(row['b_count'])
        delta=mean(mean(diff(x,y)) for x,y in zip(a,b))*100
        assert abs(delta-float(row['delta_pp']))<0.00006
    print('Matched RAG, first epoch',[[sum(vals[arm,str(seed),'rag','first_epoch']) for seed in (7,42,2026)] for arm in ('single','set')])
    time=panel(V/'time_vectors.csv','arm seed at track',54)
    timing=read(V/'time_total.json')
    cost={(r['arm'],int(r['seed'])):r for r in table(V/'time_cost.csv')}
    assert len(timing['chains'])==9
    for x in timing['chains']:
        arm=x['arm'];s=x['seed']
        total=sum(float(cost[a,s]['seconds']) for a in ('PD' if arm=='D' else 'M'+arm))
        assert abs(total-x['seconds'])<1e-6 and abs(total-3600)<=72
    for x in table(V/'time_validation.csv'):
        for k in ['closed','rag']:
            tag='end' if int(x['budget']) in (600,3000) else 'sec'+x['budget']
            assert sum(time[x['arm'],x['seed'],tag,k])==int(x[k])
    for arm in 'MCDE':
        print(arm,'closed, retrieved',[[sum(time[arm,s,'end',t]) for s in ('7','42','2026')] for t in ('closed','rag')])
    print('PASS: 21 main rows, 6 primary contrasts, 18 budget chains,',len(pairs),'internal contrasts.')
if __name__=='__main__':main()
