"""Score committed full STARD development panels using the selected retrieval method."""
import csv
import json
import numpy as np
from eval_citation import citation, refs
from pack import W, digest
from prepare import cite
from score import grouped_bootstrap
from unify import records
from dev_receipts import panels as verified_panels
from variants import parent_labels


def write(name, rows):
    if not rows:
        return
    dest=W/'results'/name
    tmp=dest.with_suffix('.part')
    with tmp.open('w') as f:
        out=csv.DictWriter(f,fieldnames=rows[0]);out.writeheader();out.writerows(rows)
    tmp.replace(dest)


def main():
    ids={r['id']:r for r in records(W/'splits/stard_development.jsonl') if r['split']=='dev'}
    keys=sorted(ids)
    gold=[{v for text in ids[k]['gold'] if (v:=citation(cite(text)))} for k in keys]
    assert len(keys)==64 and all(gold)
    groups=[ids[k]['group_id'] for k in keys]; strata=[min(3,len(v)) for v in gold]
    panels={};summary=[];paired=[]
    for scale,stage,condition,meta,rows in verified_panels():
        data={r["id"]:r for r in rows}
        key=(scale,stage,condition)
        assert key not in panels
        hit=np.array([float(citation(data[k]['prediction']) in g) for k,g in zip(keys,gold)])
        panels[key]=np.column_stack((hit,np.ones_like(hit)))
        latency=[r['generation_seconds']+r['retrieval_seconds'] for r in data.values()]
        summary.append(dict(scale=scale,stage=stage,condition=condition,n=len(keys),strict_hits=int(sum(hit)),strict_hit1=float(hit.mean()),p95_seconds=np.quantile(latency,.95),predictions_sha256=meta['sha256']))
    for (scale,stage,cond),values in panels.items():
        for parent,basecond in [(stage,{'laws':'closed','laws_cases':'laws'}.get(cond)),(parent_labels(stage),cond)]:
            ref=panels.get((scale,parent,basecond))
            if ref is None:continue
            lo,hi=grouped_bootstrap(values,ref,groups,strata)
            paired.append(dict(scale=scale,stage=stage,condition=cond,baseline=parent,baseline_condition=basecond,n=len(keys),delta=(values[:,0]-ref[:,0]).mean(),ci_low=lo,ci_high=hi))
    write('full_dev_panel.csv',summary);write('full_dev_paired.csv',paired)


if __name__=='__main__':main()
