"""Merge only locked runs and classify evidence errors against the archived corpus."""
import collections
import csv
import json
import sqlite3
from contextlib import ExitStack

from eval_citation import citation, refs
from laws import sha
from pack import W, digest
from prepare import cite
from visible_citations import replay
from unify import records


def main():
    lock = json.loads((W / 'configs/final_lock.json').read_text())
    assert digest(W / 'splits/test_gold.jsonl') == lock['gold_hash']
    assert digest(W / 'splits/locked_test_inputs.jsonl') == lock['input_hash']
    questions = {r['id']: r['question'] for r in records(W / 'splits/locked_test_inputs.jsonl')}
    gold = {r['id']: r['gold'] for r in records(W / 'splits/test_gold.jsonl') if r['id'] in questions}
    root = W / 'results'
    select = json.loads((root / 'retriever_selection.json').read_text())
    assert digest(root / 'retriever_selection.json') == lock['retriever_selection_hash']
    index = sqlite3.connect(f'file:{W}/indexes/laws_all_bm25.sqlite?mode=ro', uri=True)
    valid = {v for name, in index.execute('SELECT DISTINCT name FROM docs') if (v := citation(cite(name)))}
    law_names = {v[0] for v in valid}
    counts = collections.Counter()
    replayed = {}
    with ExitStack() as stack:
        predictions = stack.enter_context((root / 'predictions.part').open('w'))
        for scale, stage, conditions in lock['combinations']:
            for cond in conditions.split(','):
                [end] = list((root / 'test' / scale / stage / cond).glob('*/complete.json'))
                path = end.parent / 'predictions.jsonl'
                assert digest(path) == json.loads(end.read_text())['sha256']
                for row in records(path):
                    assert row['model_hash'] == lock['model_hashes'][scale+'/'+stage]
                    predictions.write(json.dumps(row, ensure_ascii=False)+'\n')
                    if row['source'] not in ('stard', 'cases'):
                        continue
                    target = {y for x in gold[row['id']] if (y := citation(cite(x)))}
                    if not target:
                        continue
                    predicted = refs(row['prediction'])
                    evidence = set()
                    if cond != 'closed':
                        from pathlib import Path
                        evidence_key=(scale,cond,row['id'],row['index_hash'],row['input_tokens'],tuple(row['visible_evidence']))
                        if evidence_key not in replayed:
                            cache = Path(select['cache'][cond]) / (sha(questions[row['id']])+'.json')
                            hits = json.loads(cache.read_text())['hits'][select['method']][:select['k']]
                            replayed[evidence_key]=replay(row,questions[row['id']],hits)
                        evidence=replayed[evidence_key]
                    refused = row['prediction'].strip('。 \n') == '资料不足'
                    reasons = {'有金标样本':1, '有正确引用':bool(predicted & target),
                               '无引用':not predicted, '明确拒答':refused,
                               '快照内非金标引用数':len((predicted-target) & valid),
                               '已知法名下未收录条款数':sum(v[0] in law_names for v in predicted-valid),
                               '快照未核实法名引用数':sum(v[0] not in law_names for v in predicted-valid)}
                    if cond != 'closed':
                        reasons.update({'金标未见于可见片段':not bool(target & evidence),
                                        '金标可见但未引用':bool(target & evidence) and not bool(predicted & target)})
                    for reason, n in reasons.items():
                        counts[scale, stage, cond, row['source'], reason] += int(n)
    (root / 'predictions.part').replace(root / 'predictions.jsonl')
    with (root / 'retrieval.part').open('w') as output:
        for corpus in ('laws','laws_cases'):
            for r in records(root / f'retrieval_test_{corpus}.jsonl'):
                output.write(json.dumps(dict(r, corpus=corpus),ensure_ascii=False)+'\n')
    (root / 'retrieval.part').replace(root / 'retrieval.jsonl')
    with (root / 'citation_errors.csv').open('w') as f:
        w = csv.writer(f)
        w.writerow(['scale','stage','condition','source','category','count'])
        for keys, count in sorted(counts.items()):
            w.writerow([*keys,count])


if __name__ == '__main__':
    main()
