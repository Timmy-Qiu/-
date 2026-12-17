"""Tune on a deterministic sample of STARD train, freeze, then score the official dev set."""
import json
import random
import re
import zipfile

from common import ROOT
from npc_rag import MixedSearch, arabic, key
from hybrid_rag import HybridSearch, CONFIG, PREFIX


def save(path,value):
    tmp=path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value,ensure_ascii=False,indent=2))
    tmp.replace(path)


def score(names,gold):
    return dict(hit=int(bool(set(names[:3]) & gold)),
                recall=len(set(names[:3]) & gold)/len(gold),
                recall5=len(set(names[:5]) & gold)/len(gold))


def metrics(rows):
    return dict(n=len(rows),hit_count=sum(r['hit'] for r in rows),
                hit_at_3=sum(r['hit'] for r in rows)/len(rows),
                recall_at_3=sum(r['recall'] for r in rows)/len(rows),
                recall_at_5=sum(r['recall5'] for r in rows)/len(rows))


def main():
    with zipfile.ZipFile(ROOT/'data/stard/release.zip') as z:
        prefix='STARD-main/data/'
        names={d['id']:key(d['name']) for l in z.open(prefix+'corpus.jsonl') if (d:=json.loads(l))}
        queries=json.loads(z.read(prefix+'queries.json'))
        splits={s:{int(l.split(b'\t')[0]) for l in z.read(prefix+'example/'+s+'.query.txt').splitlines()} for s in ('train','dev')}
    assert splits['train'].isdisjoint(splits['dev'])
    dev=[q for q in queries if q['query_id'] in splits['dev'] and q['match_id']]
    dev_questions={q['问题'].strip() for q in dev}
    train=[q for q in queries if q['query_id'] in splits['train'] and q['match_id'] and q['问题'].strip() not in dev_questions]
    tune=random.Random(1907).sample(train,320)
    search=HybridSearch()
    def evaluate(dataset,variants,baseline=False):
        scores={n:[] for n in variants}
        baseline_search=MixedSearch() if baseline else None
        if baseline: scores['legacy']=[]
        results=[]
        for i in range(0,len(dataset),48):
            batch=dataset[i:i+48]
            queries=[re.sub(r'(?<=第)[0-9]+(?=条)|(?<=之)[0-9]+',arabic,q['问题']) for q in batch]
            vectors=search.encoder.vectors([PREFIX+text for text in queries])
            for q,v in zip(batch,vectors):
                gold={names[idx] for idx in q['match_id']}
                parts=search.components(q['问题'],v)
                record=dict(id=q['query_id'],gold=sorted(gold),methods={})
                for name,(weight,hop) in variants.items():
                    found=search.rank(parts,weight,hop,5)
                    exact_names=[search.names[idx] for idx in found]
                    scores[name].append(score(exact_names,gold))
                    if baseline: record['methods'][name]=exact_names
                if baseline:
                    old=[key(d['name']) for d in baseline_search.search(q['问题'],5)]
                    scores['legacy'].append(score(old,gold))
                    record['methods']['legacy']=old
                    results.append(record)
        return {k:metrics(v) for k,v in scores.items()},results
    grid={f'{w}:{h}':(w,h) for w in (.25,.45,.65,.85) for h in (0.,.06,.15)}
    tuning,_=evaluate(tune,grid)
    best=max(grid,key=lambda k:(tuning[k]['hit_count'],tuning[k]['recall_at_3'],-grid[k][1]))
    w,h=grid[best]
    settings=dict(dense_weight=w,hop=h)
    # Persist selection before any dev query is scored.
    save(ROOT/'results/hybrid_selection.json',dict(config=settings,train_ids=[q['query_id'] for q in tune],grid=tuning))
    variants=dict(bm25=(0.,0.),faiss=(1.,0.),fusion=(w,0.),two_hop=(w,h if h else .06),selected=(w,h))
    measured,records=evaluate(dev,variants,True)
    assert measured['legacy']['hit_count']==119
    selected=measured['selected']
    gain=loss=0
    for r in records:
        answers=set(r['gold'])
        old=bool(answers & set(r['methods']['legacy'][:3]))
        new=bool(answers & set(r['methods']['selected'][:3]))
        gain+=new and not old
        loss+=old and not new
    save(ROOT/'results/hybrid_dev_predictions.json',records)
    save(ROOT/'results/hybrid_dev_metrics.json',dict(config=settings,methods=measured,gained=gain,lost=loss))
    print(settings,measured,gain,loss,flush=True)
    if selected['hit_count']>measured['legacy']['hit_count']:
        save(CONFIG,settings)


if __name__=='__main__':
    main()
