"""Compare pool sizes with independent timings and freeze the size before dev evaluation."""
import json
import random
import time
import zipfile

import numpy as np
from common import ROOT
from eval_hybrid_rag import save
from npc_rag import key
from rerank_rag import RerankSearch, SETTINGS

OUT = ROOT/'results/rerank'
OUT.mkdir(exist_ok=True)
METHODS = ['baseline','rerank20','rerank50']


def run_split(search,rows,names,label):
    predictions=[]
    for n,q in enumerate(rows):
        question=q['问题']
        start=time.perf_counter()
        parts=search.components(question)
        fused=search.rank(parts,**search.settings,k=50)
        t_base=time.perf_counter()-start
        pool=search.shortlist(parts,fused,50) if not parts[3] else fused
        t_recall=time.perf_counter()-start
        rec=dict(id=q['query_id'],gold=sorted({names[i] for i in q['match_id']}),
                 pool=[search.names[i] for i in pool],exact=bool(parts[3]),
                 outputs={'baseline':[search.names[i] for i in fused[:5]]},seconds={'baseline':t_base})
        for size in ([20,50] if n%2==0 else [50,20]):
            candidates=pool[:size]
            start=time.perf_counter()
            if not parts[3]:
                order=np.argsort(-search.logits(question,candidates),kind='stable')
                candidates=[candidates[i] for i in order]
            rec['seconds'][f'rerank{size}']=t_recall+time.perf_counter()-start
            rec['outputs'][f'rerank{size}']=[search.names[i] for i in candidates[:5]]
        predictions.append(rec)
        if (n+1)%50==0:
            print(label,n+1,len(rows),flush=True)
    save(OUT/(label+'_predictions.json'),predictions)
    return summarize(predictions)


def summarize(rows):
    report={'n':len(rows)}
    for k in (20,50):
        report[f'pool_hit_count_{k}']=sum(bool(set(r['gold']) & set(r['pool'][:k])) for r in rows)
    for method in METHODS:
        hits=won=lost=0
        recall=[]
        for r in rows:
            gold=set(r['gold'])
            match=gold & set(r['outputs'][method][:3])
            base=bool(gold & set(r['outputs']['baseline'][:3]))
            hits+=bool(match)
            won+=bool(match) and not base
            lost+=base and not match
            recall.append(len(match)/len(gold))
        ms=[1000*r['seconds'][method] for r in rows]
        report[method]=dict(hits=hits,hit_at_3=hits/len(rows),recall_at_3=float(np.mean(recall)),
                            p50_ms=float(np.percentile(ms,50)),p95_ms=float(np.percentile(ms,95)),
                            gained=won,lost=lost)
    return report


def main():
    with zipfile.ZipFile(ROOT/'data/stard/release.zip') as z:
        p='STARD-main/data/'
        names={d['id']:key(d['name']) for l in z.open(p+'corpus.jsonl') if (d:=json.loads(l))}
        qs=json.loads(z.read(p+'queries.json'))
        official={s:{int(l.split(b'\t')[0]) for l in z.read(p+'example/'+s+'.query.txt').splitlines()} for s in ('train','dev')}
    tune_ids=set(json.loads((ROOT/'results/hybrid_selection.json').read_text())['train_ids'])
    tune=[q for q in qs if q['query_id'] in tune_ids]
    dev=[q for q in qs if q['query_id'] in official['dev'] and q['match_id']]
    used={q['问题'].strip() for q in tune+dev}
    reserve=[]
    for q in qs:
        if q['query_id'] in official['train'] and q['match_id'] and q['问题'].strip() not in used:
            reserve.append(q)
            used.add(q['问题'].strip())
    holdout=random.Random(88107).sample(reserve,160)
    assert len(tune)==320 and len(dev)==308 and tune_ids.isdisjoint(official['dev'])
    search=RerankSearch()
    search.logits('检索预热',list(range(20)))
    t=run_split(search,tune,names,'tune')
    size=max((20,50),key=lambda k:(t[f'rerank{k}']['hits'],t[f'rerank{k}']['recall_at_3'],-k))
    save(SETTINGS,dict(pool=size))
    save(OUT/'selection.json',dict(pool=size,tune=t,holdout_ids=[q['query_id'] for q in holdout]))
    for label,rows in [('dev',dev),('holdout',holdout)]:
        m=run_split(search,rows,names,label)
        save(OUT/(label+'_metrics.json'),m)
        print(label,m,flush=True)


if __name__=='__main__':
    main()
