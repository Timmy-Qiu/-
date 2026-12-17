"""Evaluate the same held-out items before and after each primary CPT milestone."""
import json
import os
import subprocess
import time

from pack import W, digest
from series import checkpoint


def main():
    for scale in ('test2', 'test3'):
        parent = None
        while parent is None:
            parent = checkpoint(scale, 'cpt', 7)
            if parent is None:
                time.sleep(60)
        for stage, adapter in [('base', 'base'), ('cpt', str(parent))]:
            destination = W / 'results/ppl' / scale / f'{stage}.json'
            identity = digest(W / f'manifests/{scale}.weights.json') if stage == 'base' else digest(parent / 'adapter_model.safetensors')
            if destination.exists() and json.loads(destination.read_text()).get('model_hash') == identity:
                continue
            command = [str(W / 'src/gpu.sh'), os.environ['PY'], '-u',
                       str(W / 'src/perplexity.py'), '--scale', scale, '--stage', stage, '--parent', adapter]
            with (W / f'logs/{scale}-ppl-{stage}.log').open('a') as log:
                subprocess.run(command, stdout=log, stderr=subprocess.STDOUT, check=True)


if __name__ == '__main__':
    main()
