"""Translate experiment stage names into verified checkpoint paths."""
import argparse
from pathlib import Path

from pack import W
from variants import resolve
from series import alignment_script

ALIGN = {'dpo', 'grpo', 'dpo_grpo', 'sft_grpo'}
PARENTS = {'cpt_sft': 'cpt', 'dpo': 'cpt_sft', 'grpo': 'cpt_sft', 'dpo_grpo': 'dpo', 'sft_grpo': 'sft'}


def train(command, arguments, run):
    parser = argparse.ArgumentParser(prog='b11.py ' + command)
    parser.add_argument('--scale', choices=['test1', 'test2', 'test3'], required=True)
    group = parser.add_mutually_exclusive_group(required=True)
    group.add_argument('--stage')
    if command == 'smoke':
        group.add_argument('--stages')
        parser.add_argument('--steps', type=int, choices=[3], default=3)
    parser.add_argument('--seed', type=int, default=7)
    parser.add_argument('--parent')
    parser.add_argument('--recipe', default='mix20k')
    parser.add_argument('--milestones', choices=['500,2000'])
    args = parser.parse_args(arguments)
    if args.milestones and args.stage != 'disc_sft':
        parser.error('--milestones 500,2000 仅用于 DISC 子集训练')
    stages = (args.stage or args.stages).split(',')
    smoke = command == 'smoke'
    for stage in stages:
        if smoke and stage in ('rag', 'eval'):
            run('generate.py', ['--scale', args.scale, '--stage', 'base', '--split', 'dev',
                '--limit', '3', '--conditions', 'laws,laws_cases' if stage == 'rag' else 'closed'], True)
            continue
        if smoke and stage == 'plot':
            run('figures.py')
            continue
        if stage not in ALIGN | {'cpt', 'sft', 'cpt_sft', 'disc_sft'}:
            parser.error('未知阶段 ' + stage)
        parent = args.parent or PARENTS.get(stage, 'base')
        if parent != 'base' and not Path(parent).is_dir():
            label = parent + (f'@{args.seed}' if args.seed != 7 else '')
            parent = resolve(args.scale, label)
            if not parent:
                raise FileNotFoundError(f'{args.scale}/{label} 正式父检查点尚未完成')
        for recipe in (['disc500', 'disc2k'] if args.milestones else [args.recipe]):
            opts = ['--scale', args.scale, '--stage', stage, '--seed', str(args.seed), '--parent', str(parent)]
            if stage not in ALIGN:
                opts += ['--recipe', recipe]
            run(alignment_script(args.scale,stage) if stage in ALIGN else 'train_lm.py', opts + (['--smoke'] if smoke else []), True)
