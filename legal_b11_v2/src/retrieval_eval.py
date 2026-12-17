import argparse,collections,csv,json,math,statistics,time
from pathlib import Path
import numpy as np
from dense import Retriever,config
from prepare import cite
from citation_v2 import citation
from laws import W,sha
from pack import digest
from unify import records
def article(name):
    c=citation(cite(name))
    return c if c else (name.replace('《','').replace('》',''),)
def scores(gold,names):
    result={}
    for k in [1,3,5,10]:
        found=len(gold.intersection(names[:k]));result[f'hit@{k}']=int(found>0);result[f'recall@{k}']=found/len(gold)
    result['mrr@10']=next((1/i for i,s in enumerate(names[:10],1) if s in gold),0.)
    result['ndcg@10']=sum((s in gold)/math.log2(i+2) for i,s in enumerate(names[:10]))/sum(1/math.log2(i+2) for i in range(min(10,len(gold))))
    return result
def main():
    p=argparse.ArgumentParser();p.add_argument('--split',required=True,choices=['dev','test']);p.add_argument('--corpus',required=True,choices=['laws','laws_cases']);args=p.parse_args()
    if args.split=='test':
        lock=json.loads((W/'configs/final_lock.json').read_text());path=W/'splits/locked_test_inputs.jsonl';assert digest(path)==lock['input_hash']
        # All generation queries need frozen evidence; only STARD has explicit retrieval relevance here.
        queries=list(records(path));gold={r['id']:r['gold'] for r in records(W/'splits/test_gold.jsonl') if r['id'].startswith('stard-')}
    else:
        queries=[r for r in records(W/'splits/stard_development.jsonl') if r['split']=='dev'];gold={r['id']:r['gold'] for r in queries}
    retriever=Retriever(args.corpus)
    _,meta=config(args.corpus);hashes=[digest(W/f'manifests/{meta}.json'),digest(W/f'manifests/dense_{args.corpus}.json'),digest(Path(__file__)),digest(W/'src/dense.py')]
    folder=W/'cache/ranked'/sha('|'.join(hashes))[:16];folder.mkdir(parents=True,exist_ok=True)
    cover={article(name) for name, in retriever.db.execute("SELECT DISTINCT name FROM docs WHERE name NOT LIKE '[案例]%'")}
    summary=collections.defaultdict(list);record_path=W/f'results/retrieval_{args.split}_{args.corpus}.jsonl';tmp=record_path.with_suffix('.part')
    with tmp.open('w') as f:
        for r in queries:
            prompt=r['question'];key=folder/(sha(prompt)+'.json')
            if key.exists():saved=json.loads(key.read_text())
            else:
                ranked,times=retriever.rank(prompt)
                saved=dict(hits={m:[{k:h[k] for k in ('chunk_id','name','body')} for h in hits[:50]] for m,hits in ranked.items()},seconds=times)
                part=key.with_suffix('.part');part.write_text(json.dumps(saved,ensure_ascii=False));part.replace(key)
            if r['id'] not in gold:continue
            g={article(s) for s in gold[r['id']]};coverage=len(g&cover)/len(g)
            for method,hits in saved['hits'].items():
                names=list(dict.fromkeys(article(h['name']) for h in hits))
                stats=scores(g,names)
                row=dict(id=r['id'],group_id=r['group_id'],method=method,coverage=coverage,seconds=saved['seconds'][method],ranked_ids=[h['chunk_id'] for h in hits],case_hits_10=sum(h['name'].startswith('[案例]') for h in hits[:10]),**stats)
                f.write(json.dumps(row)+'\n');summary[method].append(row)
    tmp.replace(record_path)
    result={}
    for method,pool in summary.items():
        subset=[r for r in pool if r['coverage']>0]
        names=list(scores({'a'},['a']))
        result[method]=dict(n=len(pool),coverable_n=len(subset),coverage=np.mean([r['coverage'] for r in pool]),p50=np.median([r['seconds'] for r in pool]),p95=np.quantile([r['seconds'] for r in pool],.95),all={k:np.mean([r[k] for r in pool]) for k in names},coverable={k:np.mean([r[k] for r in subset]) for k in names} if subset else {})
    path=W/f'results/retrieval_{args.split}_{args.corpus}.json'
    path.write_text(json.dumps(dict(cache=str(folder),methods=result,hashes=hashes),indent=2))
    if args.split=='dev' and all((W/f'results/retrieval_dev_{c}.json').exists() for c in ['laws','laws_cases']):
        by={c:json.loads((W/f'results/retrieval_dev_{c}.json').read_text()) for c in ['laws','laws_cases']}
        method=max(by['laws']['methods'],key=lambda m:(by['laws']['methods'][m]['all']['recall@3'],-by['laws']['methods'][m]['p95']))
        (W/'results/retriever_selection.json').write_text(json.dumps(dict(method=method,k=3,rule='法规库开发集 Recall@3，平分取 P95 更低者；案例条件固定同一方法',cache={c:v['cache'] for c,v in by.items()},evidence_versions={c:v['hashes'] for c,v in by.items()}),ensure_ascii=False,indent=2))
if __name__=='__main__':main()
