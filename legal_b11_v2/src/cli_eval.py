"""Dispatch the documented research commands against a single frozen workspace."""
import argparse
import json
from pathlib import Path

import yaml

from pack import W, digest


def dispatch(command, arguments, run):
    parser = argparse.ArgumentParser(prog='b11.py ' + command)
    if command in ('evaluate', 'lock'):
        parser.add_argument('--matrix', type=Path, default=W / 'configs/matrix.yaml')
    if command in ('evaluate', 'retrieve-eval'):
        parser.add_argument('--split', required=True, choices=['dev', 'test'])
    if command in ('evaluate', 'retrieve-eval', 'score'):
        parser.add_argument('--locked', action='store_true')
    if command == 'evaluate':
        parser.add_argument('--resume', action='store_true')
        parser.add_argument('--scale', choices=['test1', 'test2', 'test3'])
        parser.add_argument('--stage')
        parser.add_argument('--parent')
        parser.add_argument('--conditions')
        parser.add_argument('--limit', type=int, default=0)
    if command == 'retrieve-eval':
        parser.add_argument('--k', choices=['1,3,5,10'], default='1,3,5,10')
        parser.add_argument('--all-methods', action='store_true')
    if command == 'bootstrap':
        parser.add_argument('--paired', action='store_true')
        parser.add_argument('--replicates', type=int, choices=[10000], default=10000)
        parser.add_argument('--seed', type=int, choices=[7], default=7)
    if command == 'plot':
        parser.add_argument('--formats', choices=['png,svg,pdf,html'], default='png,svg,pdf,html')
    if command == 'report':
        parser.add_argument('--language', choices=['zh'], default='zh')
    if command == 'verify':
        parser.add_argument('--scope', choices=['final', 'leakage', 'delivery'], required=True)
    args = parser.parse_args(arguments)
    if hasattr(args, 'matrix') and args.matrix.resolve() != W / 'configs/matrix.yaml':
        parser.error('请使用已登记的 configs/matrix.yaml')
    if getattr(args, 'split', None) == 'test' and not args.locked:
        parser.error('正式测试要求 --locked')
    if command == 'retrieve-eval':
        for corpus in ['laws', 'laws_cases']:
            run('retrieval_eval.py', ['--split', args.split, '--corpus', corpus], True)
    elif command == 'evaluate':
        from variants import resolve
        cfg = yaml.safe_load(args.matrix.read_text())
        if args.split == 'test':
            jobs = json.loads((W / 'configs/final_lock.json').read_text())['combinations']
            jobs = [(s, t, c) for s, t, c in jobs
                    if (not args.scale or s == args.scale) and (not args.stage or t == args.stage)]
            if not jobs:
                parser.error('指定组合未登记在冻结清单中')
            if args.limit or any(args.conditions and args.conditions != c for _, _, c in jobs):
                parser.error('正式测试使用冻结题集和检索条件')
            if args.parent:
                for s, t, _ in jobs:
                    target = 'base' if t == 'base' else resolve(s, t)
                    if not target or Path(args.parent).resolve() != Path(target).resolve():
                        parser.error('正式测试只允许冻结的模型路径')
            for corpus in ('laws', 'laws_cases'):
                run('check_rank_cache.py', ['--corpus', corpus, '--require-complete'])
            if not (W/'splits/fixed_control_test/manifest.json').is_file():
                run('fixed_panel.py', ['--split', 'test'])
            for scale, stage, _ in jobs:
                for script in ('fixed_series.py', 'locked_series.py'):
                    run(script, ['--scale', scale, '--stage', stage])
            return
        else:
            jobs = [(scale, stage, ','.join(cfg['conditions'])) for scale, stages in cfg['priority'].items() for stage in stages]
        for scale, stage, conditions in jobs:
            if (args.scale and args.scale != scale) or (args.stage and args.stage != stage):
                continue
            parent = args.parent or ('base' if stage == 'base' else resolve(scale, stage))
            if not parent:
                raise FileNotFoundError(f'{scale}/{stage} 已完成的父检查点尚未生成')
            opts = ['--split', args.split, '--scale', scale, '--stage', stage, '--parent', str(parent),
                    '--conditions', args.conditions or conditions, '--limit', str(args.limit)]
            if not args.limit and (W/'results/retriever_selection.json').is_file():
                opts.append('--selected-retriever')
            run('generate.py', opts + (['--locked'] if args.locked else []), True)
    elif command == 'lock':
        run('lock.py')
        run('fixed_panel.py', ['--split', 'test'])
    elif command in ('score', 'bootstrap'):
        run('score.py')
        if command == 'score':
            run('locked_outputs.py')
            run('blind_review.py')
    elif command == 'report':
        run('report.py')
    elif command == 'plot':
        for script in ['summarize_progress.py', 'dev_report.py', 'figures.py', 'check_ui.py']:
            run(script)
    elif command == 'verify' and args.scope == 'delivery':
        run('verify_delivery.py', ['--check-original'])
    elif command == 'verify' and args.scope == 'leakage':
        run('leakage_checks.py')
    elif command == 'freeze':
        for name in ('freeze', 'preference_freeze', 'rag_freeze'):
            for filename, expected in json.loads((W / f'manifests/{name}.json').read_text())['files'].items():
                if digest(W / 'splits' / filename) != expected:
                    raise ValueError(filename)
    else:
        lock = json.loads((W / 'configs/final_lock.json').read_text())
        for key, name in [('matrix_hash','configs/matrix.yaml'), ('gold_hash','splits/test_gold.jsonl'),
                         ('input_hash','splits/locked_test_inputs.jsonl'), ('freeze_hash','manifests/freeze.json'),
                         ('retriever_selection_hash','results/retriever_selection.json')]:
            if digest(W / name) != lock[key]:
                raise ValueError(name)
        for name, expected in lock['code'].items():
            if digest(W / 'src' / name) != expected:
                raise ValueError(name)
