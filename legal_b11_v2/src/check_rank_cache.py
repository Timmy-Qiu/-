"""Verify cached candidate texts against signed-off SQLite snapshots without reading gold."""
import argparse
import hashlib
import json
import math
import os
import sqlite3
from collections import Counter
from contextlib import closing
from pathlib import Path

from laws import W,sha
from pack import digest
from unify import records


def fingerprint(key,name,body):
    return hashlib.sha256(json.dumps([key,name,body],ensure_ascii=False).encode()).digest()


def audit(corpus,require_complete):
    lock=json.loads((W/'configs/final_lock.json').read_text())
    inputs=W/'splits/locked_test_inputs.jsonl'
    config=W/'results/retriever_selection.json'
    assert digest(inputs)==lock['input_hash'] and digest(config)==lock['retriever_selection_hash']
    selection=json.loads(config.read_text())
    meta='bm25_archive' if corpus=='laws' else 'bm25_all_cases'
    versions=[digest(p) for p in (W/f'manifests/{meta}.json',W/f'manifests/dense_{corpus}.json',
                                  W/'src/retrieval_eval.py',W/'src/dense.py')]
    assert versions==selection['evidence_versions'][corpus]
    root=Path(selection['cache'][corpus])
    assert root==W/'cache/ranked'/sha('|'.join(versions))[:16]
    database=W/'indexes'/('laws_all_bm25.sqlite' if corpus=='laws' else 'laws_all_cases_bm25.sqlite')
    assert digest(database)==json.loads((W/f'manifests/{meta}.json').read_text())['index_sha256']
    queries=list(records(inputs))
    missing=Counter()
    seen=set()
    required=set()
    count=0
    keys=set()
    signatures=hashlib.sha256()
    for row in queries:
        key=sha(row['question'])
        file=root/(key+'.json')
        if not file.is_file():
            missing[row['source']]+=1
            continue
        raw=file.read_bytes()
        signatures.update(key.encode()+hashlib.sha256(raw).digest())
        data=json.loads(raw)
        assert set(data['hits'])==set(data['seconds'])=={'bm25','dense','hybrid','rerank'}
        assert all(math.isfinite(t) and t>=0 for t in data['seconds'].values())
        for method,hits in data['hits'].items():
            assert len(hits)<=(20 if method=='rerank' else 50)
            for hit in hits:
                assert set(hit)=={'chunk_id','name','body'}
                keys.add(hit['chunk_id'])
                required.add(fingerprint(hit['chunk_id'],hit['name'],hit['body']))
                count+=1
        seen.add(key)
    if keys:
        with closing(sqlite3.connect(f'file:{database}?mode=ro',uri=True)) as db:
            for key,name,body in db.execute('SELECT chunk_id,name,body FROM docs'):
                if key in keys:
                    required.discard(fingerprint(key,name,body))
    assert not required, f'{len(required)} cached passages missing from frozen index'
    result=dict(corpus=corpus,expected=len(queries),cached=len(queries)-sum(missing.values()),
                unique_queries=len(seen),candidate_occurrences=count,distinct_chunks=len(keys),
                missing_by_source=dict(missing),cache_digest=signatures.hexdigest(),
                input_hash=lock['input_hash'],retriever_hash=lock['retriever_selection_hash'])
    path=W/f'manifests/cache_audit_{corpus}.json'
    tmp=path.with_suffix(f'.{os.getpid()}.part')
    tmp.write_text(json.dumps(result,indent=2))
    tmp.replace(path)
    print(json.dumps(result))
    if require_complete and missing:
        raise RuntimeError('正式检索尚有未缓存题目')


if __name__=='__main__':
    parser=argparse.ArgumentParser()
    parser.add_argument('--corpus',required=True,choices=['laws','laws_cases'])
    parser.add_argument('--require-complete',action='store_true')
    opts=parser.parse_args()
    audit(opts.corpus,opts.require_complete)
