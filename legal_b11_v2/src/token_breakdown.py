"""Count actual causal answer targets per source in the frozen mixed SFT stream."""
import collections
import csv
import json

from pack import W,digest
from unify import records


def main():
    root=W/'processed/test2'
    meta=json.loads((root/'mix20k_freeze.json').read_text())['train']
    raw=W/'splits/train_sft.jsonl'
    encoded=root/'mix20k_train.jsonl'
    assert digest(raw)==meta['source_sha256'] and digest(encoded)==meta['sha256']
    sources={}
    counts=collections.defaultdict(collections.Counter)
    for row in records(raw):
        assert row['id'] not in sources
        sources[row['id']]=row['source']
        counts[row['source']]['available']+=1
    for row in records(encoded):
        group=counts[sources.pop(row['id'])]
        group['accepted']+=1
        group['targets']+=sum(y!=-100 for y in row['labels'][1:])
    assert sum(v['accepted'] for v in counts.values())==meta['accepted']
    assert sum(v['targets'] for v in counts.values())==meta['effective_targets']
    assert len(sources)==meta['excluded_overlength']
    path=W/'results/sft_token_breakdown.csv'
    tmp=path.with_suffix('.part')
    with tmp.open('w') as f:
        w=csv.writer(f);w.writerow(['source','available','accepted','overlength','targets'])
        for source,v in sorted(counts.items()):
            w.writerow([source,v['available'],v['accepted'],v['available']-v['accepted'],v['targets']])
    tmp.replace(path)


if __name__=='__main__':
    main()
