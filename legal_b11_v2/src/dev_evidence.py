"""Count strict citation successes and misses by verified visible gold evidence."""
import collections,csv,json
from pathlib import Path
from eval_citation import citation
from laws import sha
from pack import W,digest
from prepare import cite
from unify import records
from dev_receipts import panels as verified_panels
from visible_citations import replay

def main():
    gold={r['id']:r for r in records(W/'splits/stard_development.jsonl') if r['split']=='dev'}
    selection=json.loads((W/'results/retriever_selection.json').read_text())
    rows=[]
    for scale,stage,cond,_,predictions in verified_panels():
        if cond=='closed':continue
        counts=collections.Counter()
        for r in predictions:
            item=gold[r['id']];targets={citation(cite(v)) for v in item['gold']}-{None}
            cache=Path(selection['cache'][cond])/(sha(item['question'])+'.json')
            hits=json.loads(cache.read_text())['hits'][selection['method']][:selection['k']]
            visible=bool(replay(r,item['question'],hits)&targets)
            correct=citation(r['prediction']) in targets
            counts[visible,correct]+=1
        rows.append(dict(scale=scale,stage=stage,condition=cond,n=sum(counts.values()),visible_correct=counts[True,True],
            visible_miss=counts[True,False],absent_correct=counts[False,True],absent_miss=counts[False,False]))
    with (W/'results/full_dev_evidence.csv').open('w') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0]);writer.writeheader();writer.writerows(rows)

if __name__=='__main__':main()
