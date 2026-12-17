"""Seal the already executed CPU stages using independent data and integrity checks."""
import json

from pack import W, digest
from receipts import STAGES,commit,valid


def load(name):
    return json.loads((W/'manifests'/name).read_text())


def main():
    import hashlib
    from pathlib import Path
    for row in map(json.loads,(W/'manifests/sources.jsonl').read_text().splitlines()):
        path=Path(row['path'])
        assert path.stat().st_size==row['bytes'] and digest(path)==row['sha256']
    for name in ('freeze.json','preference_freeze.json','rag_freeze.json'):
        assert all(digest(W/'splits'/rel)==expected for rel,expected in load(name)['files'].items())
    cail=load('cail_official_comparison.json')
    assert cail and all(r['official_only']==r['mirror_only']==0 for r in cail.values())
    assert load('historical_results_integrity.json')['identical']==load('historical_results_integrity.json')['entries']
    assert load('lineage_index_audit.json')['status']=='DONE' and load('sft_mask_audit.json')['identical_input_and_label_stream_both_scales']
    for stage in STAGES:
        for scale in ('test2','test3'):
            commit(stage,scale)
            assert valid(stage,scale)
            print(stage,scale,'verified',flush=True)


if __name__=='__main__':
    main()
