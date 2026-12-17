"""Generate the preregistered three-condition development panel before testing."""
import json
import argparse
import os
import subprocess
import time

import yaml
from pack import W
from variants import resolve


def main():
    parser=argparse.ArgumentParser()
    parser.add_argument('--scale',choices=['test1','test2','test3'])
    parser.add_argument('--stages')
    opts=parser.parse_args()
    while not (W/'results/retriever_selection.json').is_file():
        time.sleep(60)
    cfg=yaml.safe_load((W/'configs/matrix.yaml').read_text())
    jobs=[(scale,stage) for stage in ('base','sft','cpt_sft','cpt','dpo','grpo','dpo_grpo','sft_grpo')
          for scale in ('test2','test3','test1') if stage in cfg['priority'][scale]]
    if opts.scale:jobs=[j for j in jobs if j[0]==opts.scale]
    if opts.stages:jobs=[j for j in jobs if j[1] in opts.stages.split(',')]
    while jobs:
        ran=False
        for scale,stage in jobs.copy():
            parent='base' if stage=='base' else resolve(scale,stage)
            if not parent:
                continue
            cmd=[W/'src/gpu.sh',os.environ['PY'],'-u',W/'src/generate.py','--split','dev','--scale',scale,
                 '--stage',stage,'--parent',str(parent),'--conditions',','.join(cfg['conditions']),'--selected-retriever']
            with (W/f'logs/dev-{scale}-{stage}.log').open('a') as f:
                subprocess.run(cmd,check=True,stdout=f,stderr=subprocess.STDOUT)
            jobs.remove((scale,stage));ran=True
        if not ran:
            time.sleep(60)


if __name__=='__main__':
    main()
