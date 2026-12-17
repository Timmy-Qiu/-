"""Evaluate the minimum-dev-NLL adapter of the full-corpus CPT branch."""
import argparse
import json
import subprocess
import sys
import time
from pathlib import Path

from pack import W,digest
from ppl_delta import compare


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('run',type=Path)
    run=parser.parse_args().run.resolve()
    parent=json.loads((run/'parent.json').read_text())
    scale=parent['scale']
    assert parent['stage']=='cpt' and parent['recipe']=='full' and not parent['smoke']
    freeze=W/'branches/cpt_full/processed'/scale/'cpt_freeze.json'
    assert parent['freeze']==digest(freeze) and parent['code']==digest(W/'src/train_lm.py')
    assert parent['parent']==digest(W/f'manifests/{scale}.weights.json')
    print('Waiting for completed full CPT',run,flush=True)
    while not (run/'complete.json').is_file():
        time.sleep(60)
    end=json.loads((run/'complete.json').read_text())
    adapter=run/end['best']
    assert digest(adapter/'adapter_model.safetensors')==end['best_sha256']
    destination=W/f'results/ppl/{scale}/cpt_full.json'
    if not destination.exists() or json.loads(destination.read_text())['model_hash']!=end['best_sha256']:
        subprocess.run([W/'src/gpu.sh',sys.executable,'-u',W/'src/perplexity.py',
                        '--scale',scale,'--stage','cpt_full','--parent',adapter],check=True)
    assert json.loads(destination.read_text())['model_hash']==end['best_sha256']
    compare(('cpt','cpt_full'),'ppl_full_vs_milestone.csv')


if __name__=='__main__':
    main()
