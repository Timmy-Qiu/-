"""Evaluate dense and fused law retrieval with CPU queries against the frozen GPU-built index."""
import json
import sqlite3
import time
from pathlib import Path

import faiss
import numpy as np
import torch
from transformers import AutoModel,AutoModelForSequenceClassification,AutoTokenizer

from dense import Retriever
from pack import W,digest
from retrieval_eval import article,scores
from unify import records


class QueryEncoder:
    def __init__(self):
        root=W/'raw/bge-m3'
        self.tok=AutoTokenizer.from_pretrained(root,local_files_only=True)
        self.model=AutoModel.from_pretrained(root,local_files_only=True).eval()

    @torch.inference_mode()
    def encode(self,texts):
        inputs=self.tok(texts,truncation=True,padding=True,max_length=512,return_tensors='pt')
        return torch.nn.functional.normalize(self.model(**inputs).last_hidden_state[:,0].float(),dim=1).numpy()


def main():
    torch.set_num_threads(2)
    faiss.omp_set_num_threads(2)
    import argparse
    parser=argparse.ArgumentParser()
    parser.add_argument('--corpus',choices=['laws','laws_cases'],default='laws')
    case=parser.parse_args().corpus=='laws_cases'
    stem='dense_cases_cpu_dev' if case else 'dense_cpu_dev'
    manifest=W/'manifests'/('dense_laws_cases_cpu_supplement.json' if case else 'dense_laws.json')
    info=json.loads(manifest.read_text())
    assert digest(Path(info['path']))==info['sha256']
    retriever=Retriever.__new__(Retriever)
    database='laws_all_cases_bm25.sqlite' if case else 'laws_all_bm25.sqlite'
    retriever.db=sqlite3.connect(f'file:{W}/indexes/{database}?mode=ro',uri=True)
    retriever.index=faiss.read_index(info['path'])
    retriever.encoder=QueryEncoder()
    retriever.reranker=None
    root=W.parent/'test1/models/bge-reranker-base'
    tokenizer=AutoTokenizer.from_pretrained(root,local_files_only=True)
    model=AutoModelForSequenceClassification.from_pretrained(root,local_files_only=True).eval()
    identity=digest(manifest)+digest(Path(__file__))+digest(W/'src/dense.py')
    path=W/'results'/f'{stem}.jsonl'
    done={r['id'] for r in records(path) if r['identity']==identity} if path.exists() else set()
    for row in records(W/'splits/stard_development.jsonl'):
        if row['split']!='dev' or row['id'] in done:continue
        query=row['question']
        rank,timing=retriever.rank(query)
        shortlist=rank['hybrid'][:20];t=time.monotonic();logits=[]
        with torch.inference_mode():
            for start in range(0,len(shortlist),2):
                pairs=[(query,hit['name']+'\n'+hit['body']) for hit in shortlist[start:start+2]]
                inputs=tokenizer(pairs,truncation=True,padding=True,max_length=512,return_tensors='pt')
                logits.extend(model(**inputs).logits.flatten().tolist())
        rank['rerank']=[h for _,h in sorted(zip(logits,shortlist),key=lambda x:-x[0])]+rank['hybrid'][20:]
        timing['rerank']=timing['hybrid']+time.monotonic()-t
        gold={article(v) for v in row['gold']}
        obs={m:scores(gold,list(dict.fromkeys(article(h['name']) for h in pool[:50]))) for m,pool in rank.items()}
        with path.open('a') as f:f.write(json.dumps(dict(id=row['id'],group_id=row['group_id'],identity=identity,metrics=obs,seconds=timing))+'\n')
    data=[r for r in records(path) if r['identity']==identity];assert len(data)==64
    summary={m:dict(n=len(data),p95_seconds=np.quantile([r['seconds'][m] for r in data],.95),
        **{k:np.mean([r['metrics'][m][k] for r in data]) for k in data[0]['metrics'][m]}) for m in data[0]['metrics']}
    (W/'results'/f'{stem}_summary.json').write_text(json.dumps(dict(query_device='CPU float32',passage_index=info['sha256'],methods=summary),indent=2))


if __name__=='__main__':main()
