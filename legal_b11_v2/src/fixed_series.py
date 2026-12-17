"""Run the locked choice controls independently of query retrieval, one writer per panel."""
import argparse
import fcntl
import json
import subprocess
import sys

from laws import W,sha
from pack import digest
from prepare import SYS
from unify import records


def run_panel(scale,stage,lock):
    script=W/'src/fixed_generate.py'
    root=W/'splits/fixed_control_test'
    manifest=root/'manifest.json'
    model_hash=lock['model_hashes'][scale+'/'+stage]
    assert digest(script)==lock['code'][script.name]
    metadata=json.loads(manifest.read_text())
    for name,expected in metadata['files'].items():
        assert digest(root/name)==expected
    key=sha(model_hash+digest(script)+digest(manifest)+SYS)
    folder=W/'results/fixed_control/test'/scale/stage/key[:16]
    receipt=folder/'complete.json'
    with (W/f'logs/fixed-{scale}-{stage}.lock').open('a') as guard:
        fcntl.flock(guard,fcntl.LOCK_EX)
        if not receipt.exists():
            print('等待固定候选评测',scale,stage,flush=True)
            subprocess.run([W/'src/gpu.sh',sys.executable,'-u',script,'--split','test',
                            '--scale',scale,'--stage',stage],check=True,pass_fds=(guard.fileno(),))
        end=json.loads(receipt.read_text())
        fp=folder/'predictions.jsonl'
        assert end['run_id']==key and digest(fp)==end['sha256']
        ids={r['id'] for r in records(root/'inputs.jsonl')}
        rows=list(records(fp))
        assert len(rows)==len(ids)==end['n']==metadata['included']
        assert {r['id'] for r in rows}==ids and all(r['model_hash']==model_hash for r in rows)
        print('已核验固定候选评测',scale,stage,len(rows),flush=True)


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--scale')
    parser.add_argument('--stage')
    args=parser.parse_args()
    lock=json.loads((W/'configs/final_lock.json').read_text())
    for name,expected in lock['code'].items():
        assert digest(W/'src'/name)==expected
    assert digest(W/'configs/legal_aliases.json')==lock['alias_hash']
    jobs=[(s,k) for s,k,_ in lock['combinations']
          if (not args.scale or args.scale==s) and (not args.stage or args.stage==k)]
    assert jobs
    for scale,stage in jobs:
        run_panel(scale,stage,lock)


if __name__=='__main__':
    main()
