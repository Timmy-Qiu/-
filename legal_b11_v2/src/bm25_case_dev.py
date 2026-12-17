from collections import Counter
import csv,json,sqlite3,time
import numpy as np
from pack import W
from retrieve import canonical,search
from unify import records
def main():
    before={r['id']:r for r in records(W/'results/bm25_word_dev.jsonl')}
    db=sqlite3.connect(f'file:{W}/indexes/laws_cases_bm25.sqlite?mode=ro',uri=True)
    rows=[]
    for q in records(W/'splits/stard_development.jsonl'):
        if q['split']!='dev':continue
        t=time.perf_counter();hits=search(db,q['question'],50);sec=time.perf_counter()-t
        names=list(dict.fromkeys(canonical(r['name']) for r in hits));gold=set(map(canonical,q['gold']))
        rec=dict(id=q['id'],group_id=q['group_id'],seconds=sec,case_hits_top3=sum(r['name'].startswith('[案例]') for r in hits[:3]))
        for k in [1,3,5,10]:
            count=len(gold.intersection(names[:k]));rec[f'hit@{k}']=int(count>0);rec[f'recall@{k}']=count/len(gold)
        rows.append(rec)
    with (W/'results/bm25_cases_dev.jsonl').open('w') as f:
        for r in rows:f.write(json.dumps(r)+'\n')
    out=[]
    for k in [1,3,5,10]:
        for method in ['hit','recall']:
            metric=f'{method}@{k}';x=np.array([r[metric] for r in rows]);y=np.array([before[r['id']][metric] for r in rows]);d=x-y
            rng=np.random.default_rng(7);groups={}
            for i,r in enumerate(rows):groups.setdefault(min(3,before[r['id']]['gold_count']),[]).append(i)
            ix=np.concatenate([rng.choice(v,(10000,len(v)),replace=True) for v in groups.values()],axis=1)
            lo,hi=np.quantile(d[ix].mean(1),[.025,.975]);out.append(dict(metric=metric,n=len(x),laws=y.mean(),laws_cases=x.mean(),delta=d.mean(),lo=lo,hi=hi))
    with (W/'results/bm25_cases_paired_dev.csv').open('w') as f:
        wr=csv.DictWriter(f,fieldnames=out[0]);wr.writeheader();wr.writerows(out)
if __name__=='__main__':main()
