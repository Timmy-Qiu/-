"""Run a frozen model panel once, including when multiple schedulers reach it."""
import argparse
import fcntl
import json
import subprocess
import sys
import time
from pathlib import Path

from laws import W,sha
from pack import digest
from prepare import SYS
from unify import records
from variants import resolve


def panel_done(lock,selection,ids,scale,stage,conditions):
    model=lock['model_hashes'][scale+'/'+stage]
    for condition in conditions.split(','):
        index='closed'
        if condition!='closed':
            meta='bm25_archive' if condition=='laws' else 'bm25_all_cases'
            index=json.loads((W/f'manifests/{meta}.json').read_text())['index_sha256']
        key=sha(json.dumps([lock['input_hash'],ids,model,index,lock['code']['generate.py'],SYS,'test',stage,selection]))
        root=W/'results/test'/scale/stage/condition/key[:16]
        end=root/'complete.json'
        if not end.exists():
            return False
        receipt=json.loads(end.read_text())
        assert receipt['run_id']==key and receipt['n']==len(ids)
        fp=root/'predictions.jsonl'
        assert digest(fp)==receipt['sha256']
        seen=set()
        for row in records(fp):
            assert row['id'] not in seen and row['model_hash']==model and row['index_hash']==index
            assert (row['scale'],row['stage'],row['condition'])==(scale,stage,condition)
            seen.add(row['id'])
        assert seen==set(ids)
    return True


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--scale',required=True)
    parser.add_argument('--stage')
    parser.add_argument('--wait',action='store_true')
    parser.add_argument('--check-only',action='store_true')
    args=parser.parse_args()
    lock=json.loads((W/'configs/final_lock.json').read_text())
    inputs=W/'splits/locked_test_inputs.jsonl'
    selection=W/'results/retriever_selection.json'
    assert digest(inputs)==lock['input_hash'] and digest(selection)==lock['retriever_selection_hash']
    for name,expected in lock['code'].items():
        assert digest(W/'src'/name)==expected
    selection=json.loads(selection.read_text())
    ids=[r['id'] for r in records(inputs)]
    assert len(ids)==len(set(ids))==sum(lock['counts'].values())
    jobs=[job for job in lock['combinations'] if job[0]==args.scale and (not args.stage or job[1]==args.stage)]
    assert jobs
    if args.wait:
        for corpus in ('laws','laws_cases'):
            summary=W/f'results/retrieval_test_{corpus}.json'
            while not summary.exists():
                time.sleep(60)
            subprocess.run([sys.executable,W/'src/check_rank_cache.py','--corpus',corpus,'--require-complete'],check=True)
    for scale,stage,conditions in jobs:
        parent=resolve(scale,stage) if stage!='base' else 'base'
        assert parent
        model_file=W/f'manifests/{scale}.weights.json' if stage=='base' else parent/'adapter_model.safetensors'
        assert digest(model_file)==lock['model_hashes'][scale+'/'+stage]
        with (W/f'logs/generation-{scale}-{stage}.lock').open('a') as guard:
            fcntl.flock(guard,fcntl.LOCK_EX)
            complete=panel_done(lock,selection,ids,scale,stage,conditions)
            print(scale,stage,'DONE' if complete else 'PENDING',flush=True)
            if complete or args.check_only:
                continue
            subprocess.run([W/'src/gpu.sh',sys.executable,'-u',W/'src/generate.py','--split','test','--locked',
                            '--scale',scale,'--stage',stage,'--parent',parent,'--conditions',conditions],
                           check=True,pass_fds=(guard.fileno(),))
            assert panel_done(lock,selection,ids,scale,stage,conditions)


if __name__=='__main__':
    main()
