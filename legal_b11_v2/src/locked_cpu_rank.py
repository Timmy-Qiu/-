"""Independent CPU query and reranking evaluation using frozen test indices."""
import csv
import json
import sqlite3
import time
from pathlib import Path

import faiss
import numpy as np
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from dense import Retriever, config
from dense_cpu_dev import QueryEncoder
from pack import W, digest
from prediction_resume import verified_ids
from retrieval_eval import article, scores
from unify import records


@torch.inference_mode()
def run():
    torch.set_num_threads(3)
    faiss.omp_set_num_threads(3)
    lock_path=W/'configs/final_lock.json'
    lock=json.loads(lock_path.read_text())
    for name,expected in lock['code'].items():
        assert digest(W/'src'/name)==expected
    path=W/'splits/locked_test_inputs.jsonl'
    labels=W/'splits/test_gold.jsonl'
    selection=W/'results/retriever_selection.json'
    assert digest(path)==lock['input_hash'] and digest(labels)==lock['gold_hash']
    assert digest(selection)==lock['retriever_selection_hash']
    assert digest(W/'configs/legal_aliases.json')==lock['alias_hash']
    queries={r['id']:r for r in records(path) if r['source']=='stard'}
    gold={r['id']:{article(s) for s in r['gold']} for r in records(labels) if r['id'] in queries}
    assert gold.keys()==queries.keys() and len(queries)==lock['counts']['stard']
    encoder=QueryEncoder()
    root=W.parent/'test1/models/bge-reranker-base'
    tokenizer=AutoTokenizer.from_pretrained(root,local_files_only=True)
    model=AutoModelForSequenceClassification.from_pretrained(root,local_files_only=True).eval()
    summary=[]
    for corpus in ('laws','laws_cases'):
        filename,meta=config(corpus)
        db=W/'indexes'/filename
        manifest=W/f'manifests/dense_{corpus}.json'
        versions=json.loads(selection.read_text())['evidence_versions'][corpus]
        assert digest(W/f'manifests/{meta}.json')==versions[0] and digest(manifest)==versions[1]
        info=json.loads(manifest.read_text())
        assert digest(Path(info['path']))==info['sha256'] and digest(db)==info['sqlite_hash']
        engine=Retriever.__new__(Retriever)
        engine.db=sqlite3.connect(f'file:{db}?mode=ro',uri=True)
        engine.index=faiss.read_index(info['path'])
        engine.encoder=encoder
        engine.reranker=None
        lexical={r['id']:r for r in records(W/f'results/locked_bm25_cpu_{corpus}.jsonl')}
        assert lexical.keys()==queries.keys()
        identity=digest(lock_path)+digest(Path(__file__))+digest(W/'src/dense_cpu_dev.py')+info['sha256']
        out=W/f'results/locked_rank_cpu_{corpus}.jsonl'
        done=verified_ids(out,set(queries),identity)
        for ident,row in queries.items():
            if ident in done:
                continue
            query=row['question']
            ranks,timing=engine.rank(query)
            assert [h['chunk_id'] for h in ranks['bm25']]==lexical[ident]['ranked_ids']
            shortlist=ranks['hybrid'][:20]
            start=time.perf_counter()
            logits=[]
            for offset in range(0,len(shortlist),2):
                pairs=[(query,h['name']+'\n'+h['body']) for h in shortlist[offset:offset+2]]
                inputs=tokenizer(pairs,truncation=True,padding=True,max_length=512,return_tensors='pt')
                logits.extend(model(**inputs).logits.flatten().tolist())
            ranks['rerank']=[h for _,h in sorted(zip(logits,shortlist),key=lambda v:-v[0])]
            timing['rerank']=timing['hybrid']+time.perf_counter()-start
            metrics={}
            for method,hits in ranks.items():
                names=list(dict.fromkeys(article(h['name']) for h in hits[:50]))
                metrics[method]=scores(gold[ident],names)
            result=dict(id=ident,group_id=row['group_id'],model_hash=identity,metrics=metrics,
                        coverable=lexical[ident]['coverable'],timings=timing,
                        ranked_ids={m:[h['chunk_id'] for h in hits[:50]] for m,hits in ranks.items()})
            with out.open('a') as f:
                f.write(json.dumps(result)+'\n')
            done.add(ident)
            if len(done)%10==0:
                print(corpus,len(done),flush=True)
        engine.db.close()
        del engine
        assert verified_ids(out,set(queries),identity)==set(queries)
        rows=list(records(out))
        for subset in ('all','coverable'):
            pool=[r for r in rows if subset=='all' or r['coverable']]
            for method in ('bm25','dense','hybrid','rerank'):
                times=[r['timings'][method] for r in pool]
                values={m:np.mean([r['metrics'][method][m] for r in pool]) for m in pool[0]['metrics'][method]}
                summary.append(dict(corpus=corpus,subset=subset,method=method,n=len(pool),
                                    p50=np.median(times),p95=np.quantile(times,.95),**values))
        with (W/'results/locked_rank_cpu.csv').open('w') as f:
            writer=csv.DictWriter(f,fieldnames=summary[0])
            writer.writeheader()
            writer.writerows(summary)


if __name__=='__main__':
    run()
