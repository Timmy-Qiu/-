"""Recompute paired retrieval differences on whole STARD groups."""
import csv
import json
import numpy as np
from pack import W,digest
from score import grouped_bootstrap
from unify import records


def main():
    lock=json.loads((W/'configs/final_lock.json').read_text())
    path=W/'splits/locked_test_inputs.jsonl'
    assert digest(path)==lock['input_hash']
    groups={r['id']:r['group_id'] for r in records(path) if r['source']=='stard'}
    methods=('bm25','dense','hybrid','rerank')
    pools={}
    comparisons=[]
    for corpus in ('laws','laws_cases'):
        rows=list(records(W/f'results/locked_rank_cpu_{corpus}.jsonl'))
        assert len(rows)==len(groups) and {r['id']:r['group_id'] for r in rows}==groups
        pools[corpus]={r['id']:r for r in rows}
        comparisons.append((corpus,'rerank',corpus,'hybrid'))
    comparisons.extend(('laws_cases',m,'laws',m) for m in methods)
    results=[]
    for subset in ('all','coverable'):
        ids=sorted(k for k in groups if subset=='all' or pools['laws'][k]['coverable'])
        strata=[pools['laws'][k]['coverable'] for k in ids]
        assert strata==[pools['laws_cases'][k]['coverable'] for k in ids]
        for corpus,method,control,baseline in comparisons:
            for metric in pools[corpus][ids[0]]['metrics'][method]:
                a,b=[np.array([[pools[c][k]['metrics'][m][metric],1.] for k in ids])
                     for c,m in [(corpus,method),(control,baseline)]]
                low,high=grouped_bootstrap(a,b,[groups[k] for k in ids],strata)
                results.append(dict(subset=subset,corpus=corpus,method=method,control=control,
                                    baseline=baseline,metric=metric,n=len(ids),
                                    delta=(a[:,0]-b[:,0]).mean(),ci_low=low,ci_high=high))
    with (W/'results/locked_rank_cpu_paired.csv').open('w') as f:
        writer=csv.DictWriter(f,fieldnames=results[0])
        writer.writeheader()
        writer.writerows(results)


if __name__=='__main__':
    main()
