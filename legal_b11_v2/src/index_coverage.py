"""Measure the pre-ranking coverage of locked STARD references without generating answers."""
import csv
import json
import sqlite3
from contextlib import closing

from dense import config
from pack import W, digest
from retrieval_eval import article
from unify import records


def main():
    lock=json.loads((W/'configs/final_lock.json').read_text())
    assert digest(W/'splits/locked_test_inputs.jsonl')==lock['input_hash']
    assert digest(W/'splits/test_gold.jsonl')==lock['gold_hash']
    for script in ('retrieval_eval.py','dense.py','citation_v2.py','reward.py','prepare.py'):
        assert digest(W/'src'/script)==lock['code'][script]
    assert digest(W/'configs/legal_aliases.json')==lock['alias_hash']
    selection=W/'results/retriever_selection.json'
    assert digest(selection)==lock['retriever_selection_hash']
    versions=json.loads(selection.read_text())['evidence_versions']
    ids={r['id'] for r in records(W/'splits/locked_test_inputs.jsonl') if r['source']=='stard'}
    gold={r['id']:{article(s) for s in r['gold']} for r in records(W/'splits/test_gold.jsonl') if r['id'] in ids}
    assert ids==gold.keys() and all(gold.values())
    rows=[]
    for corpus in ('laws','laws_cases'):
        filename,meta=config(corpus)
        manifest=W/f'manifests/{meta}.json'
        assert digest(manifest)==versions[corpus][0]
        database=W/'indexes'/filename
        assert digest(database)==json.loads(manifest.read_text())['index_sha256']
        with closing(sqlite3.connect(f'file:{database}?mode=ro',uri=True)) as con:
            available={article(name) for name, in con.execute("SELECT DISTINCT name FROM docs WHERE name NOT LIKE '[案例]%'")}
        matched=[len(values & available) for values in gold.values()]
        totals=[len(values) for values in gold.values()]
        rows.append(dict(corpus=corpus,questions=len(ids),all_targets=sum(totals),covered_targets=sum(matched),
                         no_target=sum(n==0 for n in matched),partial=sum(0<n<t for n,t in zip(matched,totals)),
                         full=sum(n==t for n,t in zip(matched,totals)),mean_coverage=sum(n/t for n,t in zip(matched,totals))/len(ids)))
    path=W/'results/locked_stard_index_coverage.csv';temp=path.with_suffix('.part')
    with temp.open('w') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0]);writer.writeheader();writer.writerows(rows)
    temp.replace(path)


if __name__=='__main__':
    main()
