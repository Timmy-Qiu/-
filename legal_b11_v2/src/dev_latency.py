"""Compare timed generation and retrieval components on the complete matched STARD panel."""
import json
import collections
import numpy as np
from pack import W,digest
from unify import records
from dev_receipts import panels as verified_panels
from dev_panel_score import write

def main():
    items={r['id']:r for r in records(W/'splits/stard_development.jsonl') if r['split']=='dev'}
    keys=sorted(items)
    groups=collections.defaultdict(list)
    for i,k in enumerate(keys):groups[items[k]['group_id']].append(i)
    bins=collections.defaultdict(list)
    for rows in groups.values():
        strata={min(3,len(items[keys[i]]['gold'])) for i in rows}
        assert len(strata)==1
        bins[next(iter(strata))].append(rows)
    rng=np.random.default_rng(7);panels={};stats=[];deltas=[]
    for scale,stage,cond,_,rows in verified_panels():
        data={r["id"]:r for r in rows}
        row=dict(scale=scale,stage=stage,condition=cond,n=len(keys))
        timings={field:np.array([data[k][field] for k in keys]) for field in ('retrieval_seconds','first_token_seconds','generation_seconds')}
        timings['retrieval_plus_generation']=timings['retrieval_seconds']+timings['generation_seconds']
        timings['output_tokens_per_generation_second']=np.array([data[k]['output_tokens'] for k in keys])/timings['generation_seconds']
        for name,values in timings.items():
            row[name+'_p50'],row[name+'_p95']=np.quantile(values,[.50,.95])
        stats.append(row);panels[scale,stage,cond]=timings['retrieval_plus_generation']
    # Draw whole groups once per replicate and reuse the paired draws for every contrast.
    samples=[]
    for _ in range(10000):
        ids=[i for cluster in bins.values() for j in rng.integers(len(cluster),size=len(cluster)) for i in cluster[j]]
        samples.append(ids)
    for (scale,stage,cond),values in panels.items():
        control={'laws':'closed','laws_cases':'laws'}.get(cond)
        if (scale,stage,control) not in panels:continue
        base=panels[scale,stage,control]
        if len({len(s) for s in samples})==1:
            index=np.asarray(samples);draw=np.quantile(values[index],.95,axis=1)-np.quantile(base[index],.95,axis=1)
        else:draw=[np.quantile(values[s],.95)-np.quantile(base[s],.95) for s in samples]
        lo,hi=np.quantile(draw,[.025,.975])
        deltas.append(dict(scale=scale,stage=stage,condition=cond,baseline=control,n=len(keys),
            delta_p95_seconds=np.quantile(values,.95)-np.quantile(base,.95),ci_low=lo,ci_high=hi))
    write('full_dev_latency.csv',stats);write('full_dev_latency_paired.csv',deltas)

if __name__=='__main__':main()
