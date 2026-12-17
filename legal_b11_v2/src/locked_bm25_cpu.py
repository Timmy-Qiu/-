"""Run an independent CPU BM25 baseline on locked STARD questions."""
import csv
import json
import sqlite3
import time
from contextlib import closing

import numpy as np

from dense import config
from pack import W, digest
from retrieval_eval import article, scores
from retrieve import search
from unify import records


def main():
    lock=json.loads((W/'configs/final_lock.json').read_text())
    inputs=W/'splits/locked_test_inputs.jsonl'
    labels=W/'splits/test_gold.jsonl'
    assert digest(inputs)==lock['input_hash'] and digest(labels)==lock['gold_hash']
    for file,expected in lock['code'].items():
        assert digest(W/'src'/file)==expected
    assert digest(W/'configs/legal_aliases.json')==lock['alias_hash']
    questions={r['id']:r for r in records(inputs) if r['source']=='stard'}
    gold={r['id']:{article(s) for s in r['gold']} for r in records(labels) if r['id'] in questions}
    assert len(questions)==lock['counts']['stard'] and gold.keys()==questions.keys()
    summary=[]
    for corpus in ('laws','laws_cases'):
        filename,meta=config(corpus)
        database=W/'indexes'/filename
        assert digest(database)==json.loads((W/f'manifests/{meta}.json').read_text())['index_sha256']
        path=W/f'results/locked_bm25_cpu_{corpus}.jsonl'
        temp=path.with_suffix('.part')
        with closing(sqlite3.connect(f'file:{database}?mode=ro',uri=True)) as db, temp.open('w') as out:
            cover={article(name) for name, in db.execute("SELECT DISTINCT name FROM docs WHERE name NOT LIKE '[案例]%'")}
            search(db,'合同履行',50)
            for ident,r in questions.items():
                start=time.perf_counter()
                hits=search(db,r['question'],50)
                seconds=time.perf_counter()-start
                names=list(dict.fromkeys(article(h['name']) for h in hits))
                row=dict(id=ident,group_id=r['group_id'],seconds=seconds,ranked_ids=[h['chunk_id'] for h in hits],
                         coverable=bool(gold[ident]&cover),**scores(gold[ident],names))
                out.write(json.dumps(row)+'\n')
        temp.replace(path)
        rows=list(records(path))
        for subset in ('all','coverable'):
            pool=[r for r in rows if subset=='all' or r['coverable']]
            values={m:np.mean([r[m] for r in pool]) for m in scores({'x'},['x'])}
            seconds=[r['seconds'] for r in pool]
            summary.append(dict(corpus=corpus,subset=subset,n=len(pool),p50=np.median(seconds),p95=np.quantile(seconds,.95),**values))
        print(corpus,len(rows),flush=True)
    with (W/'results/locked_bm25_cpu.csv').open('w') as out:
        writer=csv.DictWriter(out,fieldnames=summary[0])
        writer.writeheader()
        writer.writerows(summary)


if __name__=='__main__':
    main()
