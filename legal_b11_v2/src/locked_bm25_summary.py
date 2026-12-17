"""Paired case-index effect for the independent CPU lookup on the locked STARD set."""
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
    keys=sorted(groups)
    data=[]
    for corpus in ('laws','laws_cases'):
        rows=list(records(W/f'results/locked_bm25_cpu_{corpus}.jsonl'))
        assert len(rows)==len(keys) and {r['id']:r['group_id'] for r in rows}==groups
        data.append({r['id']:r for r in rows})
    assert all(data[0][i]['coverable']==data[1][i]['coverable'] for i in keys)
    summary=[]
    for subset in ('all','coverable'):
        ids=[i for i in keys if subset=='all' or data[0][i]['coverable']]
        for metric in ('hit@1','hit@3','hit@5','hit@10','recall@1','recall@3','recall@5','recall@10','mrr@10','ndcg@10'):
            base,augmented=[np.array([[pool[i][metric],1.] for i in ids]) for pool in data]
            low,high=grouped_bootstrap(augmented,base,[groups[i] for i in ids],[data[0][i]['coverable'] for i in ids])
            summary.append(dict(subset=subset,metric=metric,n=len(ids),laws=base[:,0].mean(),
                                laws_cases=augmented[:,0].mean(),delta=(augmented[:,0]-base[:,0]).mean(),
                                ci_low=low,ci_high=high))
    with (W/'results/locked_bm25_cpu_paired.csv').open('w') as f:
        writer=csv.DictWriter(f,fieldnames=summary[0])
        writer.writeheader()
        writer.writerows(summary)


if __name__=='__main__':
    main()
