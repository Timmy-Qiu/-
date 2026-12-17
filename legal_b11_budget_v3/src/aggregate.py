"""Rebuild accuracy tables from success/failure counts, without raw records."""
from pathlib import Path
import csv
def rebuild(folder):
    def read(name):
        with (folder/(name+'.csv')).open() as f:return list(csv.DictReader(f))
    out={}
    for r in read('outcome_counts'):
        key=r['scale'],r['seed'],r['method']
        k=r['metric'];z=out.setdefault(key,dict(scale=key[0],seed=key[1],method=key[2]))
        assert k+'_pct' not in z
        c=int(r['positive']);n=c+int(r['negative'])
        z.update({k+'_count':c,k+'_n':n,k+'_pct':100*c/n})
    for x in read('by_seed'):
        r=out[x['scale'],x['seed'],x['method']]
        assert all(abs(float(x[k])-v)<1e-9 for k,v in r.items() if k.endswith(('_pct','_n','_count')))
    main=[x for x in out.values() if x['seed']=='7']
    assert len(main)==21 and all(r['stard_n']==150 and r['cmmlu_n']==300 and r['refusal_n']==36 for r in main)
    target=folder/'recomputed_main.csv'
    with target.open('w') as f:
        writer=csv.DictWriter(f,list(main[0]));writer.writeheader();writer.writerows(main)
    print('Reconstructed',len(main),'primary conditions')
    if (folder/'judge_agreement.csv').exists():
        check_review(folder)
def check_review(folder):
    import json
    summary=json.loads((folder.parent/'review/results.json').read_text())
    with (folder/'fact_review.csv').open() as f:groups=list(csv.DictReader(f))
    assert len({(r['scale'],r['seed'],r['method']) for r in groups})==len(groups)==30
    for r in groups:
        assert int(r['n'])==36
        hits=sum(int(r[k]) for k in ('calendar','event','submitted','relative'))
        assert int(r['fabricated'])==hits and round(100*hits/36,2)==float(r['rate_pct'])
        assert int(r['both'])+int(r['either'])==int(r['codex'])+int(r['deepseek'])
    for k in ('primary','all'):
        group=[r for r in groups if k=='all' or (r['seed']=='7' and r['method'] in list('ABMCDEF'))]
        for key,count in summary[k].items():
            if not key.endswith('_pct'):assert sum(int(r[key]) for r in group)==count
        assert round(100*summary[k]['fabricated']/summary[k]['n'],2)==summary[k]['rate_pct']
    with (folder/'judge_agreement.csv').open() as f:rr=list(csv.DictReader(f))
    assert len(rr)==32
    for r in rr:
        both,x,y,no=[int(r[t]) for t in ('both','codex_only','deepseek_only','neither')]
        n=both+x+y+no
        expected=(both+x)*(both+y)+(no+x)*(no+y)
        assert n==int(r['n']) and round(100*(both+no)/n,2)==float(r['agreement_pct'])
        if n*n!=expected:assert round((n*(both+no)-expected)/(n*n-expected),5)==float(r['kappa'])
        if r['format']=='named' and r['field']=='fabricated' and r['unit'] in ('primary','all'):
            result=summary[r['unit']]
            assert (both,both+x+y)==(result['both'],result['either'])
    print('Verified 30 case-fact panels and 32 agreement rows')

if __name__=='__main__':
    import sys
    rebuild(Path(sys.argv[1]) if len(sys.argv)>1 else Path(__file__).resolve().parents[2]/'report/test3_b11_budget/tables')
