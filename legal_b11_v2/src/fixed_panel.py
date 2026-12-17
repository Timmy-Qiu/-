"""Freeze a gold-containing, three-choice STARD control independently of retrieval."""
import argparse
import collections
import json
import zipfile
from pathlib import Path

from eval_citation import citation
from laws import W, sha
from pack import digest
from prepare import cite
from unify import records


def write_rows(path, rows):
    temp = path.with_suffix('.part')
    with temp.open('w') as output:
        for row in rows:
            output.write(json.dumps(row, ensure_ascii=False) + '\n')
    temp.replace(path)


def prepare(split):
    corpus = W.parent / 'test1/data/stard/release.zip'
    if split == 'dev':
        rows = [r for r in records(W/'splits/stard_development.jsonl') if r['split'] == 'dev']
    else:
        lock = json.loads((W/'configs/final_lock.json').read_text())
        inputs, gold = W/'splits/locked_test_inputs.jsonl', W/'splits/test_gold.jsonl'
        assert digest(inputs) == lock['input_hash'] and digest(gold) == lock['gold_hash']
        assert digest(Path(__file__)) == lock['code']['fixed_panel.py']
        assert digest(corpus) == lock['fixed_corpus_hash']
        assert digest(W/'configs/legal_aliases.json') == lock['alias_hash']
        rows = [r for r in records(inputs) if r['source'] == 'stard']
        labels = {r['id']:r['gold'] for r in records(gold)}
        rows = [dict(r, gold=labels[r['id']]) for r in rows]
    articles = collections.defaultdict(dict)
    with zipfile.ZipFile(corpus) as archive:
        for line in archive.open('STARD-main/data/corpus.jsonl'):
            item = json.loads(line)
            name = cite(item['name'])
            ref = citation(name)
            if ref:
                articles[ref[0]].setdefault(ref, name)
    inputs, keys, missing = [], [], []
    for row in rows:
        positives = [ref for s in row['gold'] if (ref := citation(cite(s)))]
        for ref in positives:
            law = articles[ref[0]]
            if ref not in law:
                continue
            negatives = sorted((r for r in law if r not in positives),
                               key=lambda r:(abs(r[1]-ref[1]), law[r]))
            if len(negatives) < 2:
                continue
            options = [law[r] for r in [ref, *negatives[:2]]]
            options.sort(key=lambda s:sha('7/fixed/'+row['id']+'/'+s))
            inputs.append(dict(id=row['id'], group_id=row['group_id'], choices=options,
                               question=row['question']+'\n从以下三项中选择最相关的一项，仅输出该法条引用。\n'+'\n'.join(options)))
            keys.append(dict(id=row['id'], gold=law[ref]))
            break
        else:
            missing.append(row['id'])
    assert inputs and len(set(r['id'] for r in inputs)) == len(inputs)
    root = W/'splits'/('fixed_control_'+split)
    root.mkdir(exist_ok=True)
    write_rows(root/'inputs.jsonl', inputs)
    write_rows(root/'gold.jsonl', keys)
    meta = dict(source_count=len(rows), included=len(inputs), excluded=missing,
                positive_positions=dict(collections.Counter(r['choices'].index(k['gold'])+1 for r,k in zip(inputs,keys))),
                corpus_sha256=digest(corpus), files={f:digest(root/f) for f in ('inputs.jsonl','gold.jsonl')})
    write_rows(root/'manifest.json', [meta])
    print(json.dumps(meta))


if __name__ == '__main__':
    parser = argparse.ArgumentParser()
    parser.add_argument('--split', choices=['dev','test'], default='dev')
    prepare(parser.parse_args().split)
