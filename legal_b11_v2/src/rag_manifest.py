"""Materialize the document-level law corpus used by the three index builds."""
import json

from pack import W, digest


def main():
    inputs = ['laws_index', 'word_index_supplement', 'word_historical_supplement']
    target = W / 'splits/rag_laws.jsonl'
    temp = target.with_suffix('.part')
    counts = {}
    ids = set()
    with temp.open('wb') as output:
        for name in inputs:
            path = W / f'processed/{name}.jsonl'
            count = 0
            with path.open('rb') as records:
                for line in records:
                    row = json.loads(line)
                    assert row['id'] not in ids and row['text'] and row['source_id']
                    assert not {'question', 'gold', 'answer'}.intersection(row)
                    ids.add(row['id'])
                    output.write(line.rstrip(b'\n') + b'\n')
                    count += 1
            counts[name] = dict(count=count, sha256=digest(path))
    temp.replace(target)
    meta = W / 'manifests/rag_freeze.json'
    temporary = meta.with_suffix('.tmp')
    temporary.write_text(json.dumps(dict(inputs=counts, documents=len(ids),
        files={target.name: digest(target), 'rag_cases.jsonl': digest(W / 'splits/rag_cases.jsonl')}), indent=2))
    temporary.replace(meta)


if __name__ == '__main__':
    main()
