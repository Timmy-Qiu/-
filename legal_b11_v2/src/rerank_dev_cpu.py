"""Measure BM25 shortlist reranking on development questions on CPU while GPUs train."""
import json,sqlite3,time,collections
from pathlib import Path
import numpy as np,torch
from transformers import AutoModelForSequenceClassification,AutoTokenizer
from pack import W,digest
from retrieve import search
from retrieval_eval import article,scores
from unify import records
def main():
    torch.set_num_threads(2);out=W/'results/rerank_cpu_dev.jsonl';model=W.parent/'test1/models/bge-reranker-base'
    tok=AutoTokenizer.from_pretrained(model,local_files_only=True);m=AutoModelForSequenceClassification.from_pretrained(model,local_files_only=True).eval()
    index=W/'indexes/laws_all_bm25.sqlite';db=sqlite3.connect(f'file:{index}?mode=ro',uri=True)
    assert (W/'manifests/bm25_archive.json').exists()
    identity=digest(W/'manifests/bm25_archive.json')+'|'+digest(Path(__file__))
    done={r['id'] for r in records(out) if r['identity']==identity} if out.exists() else set()
    with torch.inference_mode():
        for r in records(W/'splits/stard_development.jsonl'):
            if r['split']!='dev' or r['id'] in done:continue
            q=r['question'];t=time.perf_counter();docs=search(db,q,20);lex=time.perf_counter()-t;t=time.perf_counter()
            pairs=[(q,d['name']+'\n'+d['body']) for d in docs];logits=[]
            for j in range(0,len(pairs),2):
                x=tok(pairs[j:j+2],return_tensors='pt',padding=True,truncation=True,max_length=512)
                logits.extend(m(**x).logits.flatten().float().tolist())
            ranked=[d for _,d in sorted(zip(logits,docs),key=lambda t:-t[0])];g={article(v) for v in r['gold']}
            meth=lambda ds:scores(g,list(dict.fromkeys(article(d['name']) for d in ds)))
            item=dict(id=r['id'],group_id=r['group_id'],identity=identity,lexical_seconds=lex,rerank_seconds=time.perf_counter()-t,bm25=meth(docs),reranked=meth(ranked),top_ids=[d['chunk_id'] for d in ranked[:10]])
            with out.open('a') as f:f.write(json.dumps(item)+'\n')
    rows=[r for r in records(out) if r['identity']==identity];assert len(rows)==64
    (W/'results/rerank_cpu_dev_summary.json').write_text(json.dumps(dict(n=len(rows),device='CPU',shortlist=20,**{method:{k:np.mean([r[method][k] for r in rows]) for k in rows[0][method]} for method in ['bm25','reranked']},rerank_p95_seconds=np.quantile([r['rerank_seconds'] for r in rows],.95)),indent=2))
if __name__=='__main__':main()
