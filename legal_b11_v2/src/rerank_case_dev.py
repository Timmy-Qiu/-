"""Reuse measured law scores whenever the two corpora return the same candidate list."""
import json
import sqlite3
import time

import numpy as np
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from pack import W, digest
from retrieval_eval import article, scores
from retrieve import search
from unify import records


def main():
    torch.set_num_threads(2)
    base_rows = {r['id']: r for r in records(W / 'results/rerank_cpu_dev.jsonl')}
    path = W / 'results/rerank_cases_cpu_dev.jsonl'
    identity = digest(W / 'manifests/bm25_all_cases.json') + digest(W / 'src/rerank_case_dev.py')
    done = {r['id'] for r in records(path) if r['identity'] == identity} if path.exists() else set()
    law = sqlite3.connect(f'file:{W}/indexes/laws_all_bm25.sqlite?mode=ro', uri=True)
    cases = sqlite3.connect(f'file:{W}/indexes/laws_all_cases_bm25.sqlite?mode=ro', uri=True)
    model_path = W.parent / 'test1/models/bge-reranker-base'
    tok = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
    model = AutoModelForSequenceClassification.from_pretrained(model_path, local_files_only=True).eval()
    with torch.inference_mode():
        for r in records(W / 'splits/stard_development.jsonl'):
            if r['split'] != 'dev' or r['id'] in done:
                continue
            q = r['question']
            before = search(law, q, 20)
            after = search(cases, q, 20)
            same = [v['chunk_id'] for v in before] == [v['chunk_id'] for v in after]
            gold = {article(v) for v in r['gold']}
            elapsed = None
            if same:
                ranked_metrics = base_rows[r['id']]['reranked']
            else:
                t = time.monotonic()
                pairs = [(q, d['name'] + '\n' + d['body']) for d in after]
                logits = []
                for i in range(0, len(pairs), 2):
                    inputs = tok(pairs[i:i + 2], padding=True, truncation=True, max_length=512, return_tensors='pt')
                    logits.extend(model(**inputs).logits.flatten().tolist())
                ranked = sorted(zip(logits, after), key=lambda x: -x[0])
                ranked_metrics = scores(gold, list(dict.fromkeys(article(v['name']) for _, v in ranked)))
                elapsed = time.monotonic() - t
            with path.open('a') as f:
                f.write(json.dumps(dict(id=r['id'], group_id=r['group_id'], identity=identity,
                    reused_identical_shortlist=same, rerank_seconds=elapsed, reranked=ranked_metrics))+'\n')
    data = [r for r in records(path) if r['identity'] == identity]
    assert len(data) == len(base_rows) == 64
    from score import grouped_bootstrap
    result = {}
    for k in data[0]['reranked']:
        a = np.array([[r['reranked'][k], 1] for r in data])
        b = np.array([[base_rows[r['id']]['reranked'][k], 1] for r in data])
        result[k] = dict(laws=b[:, 0].mean(), laws_cases=a[:, 0].mean(), delta=(a-b)[:, 0].mean(),
                         ci95=grouped_bootstrap(a, b, [r['group_id'] for r in data]))
    (W / 'results/rerank_cases_cpu_dev_summary.json').write_text(json.dumps(dict(n=len(data),
        identical_shortlists=sum(r['reused_identical_shortlist'] for r in data), metrics=result), indent=2))


if __name__ == '__main__':
    main()
