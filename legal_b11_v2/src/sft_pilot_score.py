"""Paired generation audit for the 12-item direct-SFT pilot and its baseline."""
import csv
import json
import time

import numpy as np

from citation_v2 import citation
from pack import W, digest
from prepare import cite
from score import grouped_bootstrap
from unify import records


def panel(stage, cond):
    path=W/'results/dev/test2'/stage/cond
    runs=[f for f in path.glob('*/complete.json') if json.loads(f.read_text())['n']==12]
    if not runs:return {}
    if len(runs)!=1:raise ValueError(f'ambiguous 12-item pilot: {path}')
    fp=runs[0].parent/'predictions.jsonl'
    assert digest(fp)==json.loads(runs[0].read_text())['sha256']
    return {r['id']:r for r in records(fp)}


def main():
    while not panel('sft','laws_cases'):
        time.sleep(60)
    gold={r['id']:{citation(cite(v)) for v in r['gold']} for r in records(W/'splits/stard_development.jsonl') if r['split']=='dev'}
    pairs=[]
    for stage,cond,base,refcond in [('sft','closed','base','closed'),('sft','laws','base','laws'),
                                   ('sft','laws','sft','closed'),('sft','laws_cases','sft','laws')]:
        a,b=panel(stage,cond),panel(base,refcond)
        assert len(a)==len(b)==12 and a.keys()==b.keys()
        keys=sorted(a)
        hits=lambda pool:np.array([[float(citation(pool[k]['prediction']) in gold[k]),1.] for k in keys])
        aa,bb=hits(a),hits(b)
        lo,hi=grouped_bootstrap(aa,bb,[a[k]['group_id'] for k in keys],[min(3,len(gold[k])) for k in keys])
        pairs.append(dict(stage=stage,condition=cond,baseline=base,baseline_condition=refcond,n=len(keys),
            hits=int(aa[:,0].sum()),baseline_hits=int(bb[:,0].sum()),delta=(aa-bb)[:,0].mean(),ci_low=lo,ci_high=hi,
            p95=np.quantile([r['generation_seconds']+r['retrieval_seconds'] for r in a.values()],.95)))
    with (W/'results/sft_pilot_paired.csv').open('w') as f:
        out=csv.DictWriter(f,fieldnames=pairs[0]);out.writeheader();out.writerows(pairs)


if __name__=='__main__':main()
