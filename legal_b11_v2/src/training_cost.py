"""Tabulate measured GPU allocation intervals and optimizer timings separately."""
from training_paths import training_files, stage_name
import csv
import json
from pathlib import Path

from pack import W,digest


def main():
    starts = {}
    ended = {}
    jobfile = W / 'logs/jobs.jsonl'
    if jobfile.exists():
        for line in jobfile.read_text().splitlines():
            row = json.loads(line)
            if row['status'] == 'RUNNING':
                starts[row['job']] = row
            else:
                ended[row['job']] = row
    rows = []
    assigned=set()
    for path in training_files('events.jsonl'):
        parent = json.loads((path.parent / 'parent.json').read_text())
        events = [json.loads(line) for line in path.read_text().splitlines()]
        measured = [e for e in events if 'seconds' in e]
        if not measured:
            continue
        allocated = []
        for job, start in starts.items():
            cmd = start['cmd']
            def option(key, default):
                return cmd[cmd.index(key) + 1] if key in cmd else default
            if '--smoke' in cmd:
                continue
            if parent.get('recipe')=='full':
                if not any(Path(a).name=='full_branch.py' for a in cmd) or option('--scale',None)!=parent['scale']:
                    continue
            else:
                script=next((Path(a) for a in cmd if Path(a).name in ('train_lm.py','align.py','align_microbatch.py')),None)
                if script is None or digest(W/'src'/script.name)!=parent['code']:
                    continue
                if (option('--stage',None),option('--scale',None),int(option('--seed',7)),option('--recipe','mix20k')) != (parent['stage'],parent['scale'],parent['seed'],parent.get('recipe','mix20k')):
                    continue
            if job in assigned:
                raise ValueError('GPU job attributed to multiple runs: '+job)
            assigned.add(job)
            if job in ended and 'gpu_hours' in ended[job]:
                allocated.append(ended[job]['gpu_hours'])
        complete=(path.parent/'complete.json').is_file()
        reason='' if allocated else ('缺少完整 GPU 作业起止记录' if complete else '作业尚无结束记录')
        peaks = [e['peak_gib'] for e in measured if 'peak_gib' in e]
        rows.append(dict(scale=parent['scale'],stage=stage_name(parent),seed=parent['seed'],recipe=parent.get('recipe',''),
            run=path.parent.name,measured_updates=len(measured),
            last_invocation_elapsed_hours=((path.parent/'complete.json').stat().st_mtime-(path.parent/'parent.json').stat().st_mtime)/3600 if (path.parent/'complete.json').exists() else None,update_hours=sum(e['seconds'] for e in measured)/3600,
            peak_gib=max(peaks) if peaks else None,gpu_hours=sum(allocated) if allocated else None,gpu_hours_missing_reason=reason,
            gpu=parent.get('physical_gpu') or events[0].get('physical_gpu'),status='DONE' if (path.parent/'complete.json').exists() else 'INCOMPLETE'))
    if rows:
        with (W / 'results/training_cost.csv').open('w') as f:
            writer = csv.DictWriter(f, fieldnames=rows[0]);writer.writeheader();writer.writerows(rows)


if __name__ == '__main__':
    main()
