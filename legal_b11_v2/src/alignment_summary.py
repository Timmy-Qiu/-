"""Reconstruct training-task denominators and summarize completed alignment runs."""
import collections
import csv
import json
from functools import lru_cache

from transformers import AutoTokenizer
from pack import W,digest
from prepare import SYS
from unify import records


@lru_cache
def accepted_tasks(scale):
    base=next((W.parent/scale/'models').glob('Qwen*'))
    tok=AutoTokenizer.from_pretrained(base,local_files_only=True)
    tasks=[]
    for row in records(W/'splits/train_grpo.jsonl'):
        prefix=tok.apply_chat_template([{'role':'system','content':SYS},{'role':'user','content':row['prompt']}],
            tokenize=False,add_generation_prompt=True,enable_thinking=False)
        if len(tok.encode(prefix,add_special_tokens=False))+96<=2048:
            tasks.append(row['task'])
    return tasks


def write(name,rows):
    if not rows:return
    dest=W/'results'/name;tmp=dest.with_suffix('.part')
    with tmp.open('w') as f:
        out=csv.DictWriter(f,fieldnames=rows[0]);out.writeheader();out.writerows(rows)
    tmp.replace(dest)


def main():
    dpo=[];grpo=[]
    for end in sorted((W/'checkpoints').glob('*/*/*/complete.json')):
        scale,stage=end.relative_to(W/'checkpoints').parts[:2]
        if stage not in ('dpo','grpo','sft_grpo','dpo_grpo'):continue
        info=json.loads((end.parent/'parent.json').read_text());result=json.loads(end.read_text())
        path=end.parent/result['last']/'adapter_model.safetensors'
        assert digest(path)==result['sha256']
        events=list(records(end.parent/'events.jsonl'))
        meta=next(r for r in events if 'prompts' in r)
        if stage=='dpo':
            for r in events:
                if 'dev_win_rate' not in r:continue
                dpo.append(dict(scale=scale,seed=info['seed'],run=end.parent.name,step=r['step'],
                    train_pairs=meta['prompts'],dev_pairs=r['dev_preference_n'],
                    wins=round(r['dev_win_rate']*r['dev_preference_n']),win_rate=r['dev_win_rate'],margin=r['dev_margin']))
            continue
        tasks=accepted_tasks(scale)
        steps={r['step']:r for r in events if 'reward' in r}
        assert len(tasks)==meta['prompts'] and set(steps)==set(range(1,result['steps']+1))
        counts=collections.Counter();totals=collections.Counter()
        for step,r in steps.items():
            batch=tasks[(step-1)*4:step*4]
            for metric,task in [('reward',None),('uniform',None),('kl',None),('length',None),
                                ('empty_reply',None),('citation_exact','citation'),('citation_format','citation'),
                                ('joint_json','joint')]:
                n=len(batch) if task is None else batch.count(task)
                if n:
                    counts[metric]+=n;totals[metric]+=r[metric]*n
        grpo.append(dict(scale=scale,stage=stage,seed=info['seed'],run=end.parent.name,
            prompts=len(tasks),samples=4*len(tasks),citation_samples=4*counts['citation_exact'],
            exact_citations=round(4*totals['citation_exact']),joint_samples=4*counts['joint_json'],
            uniform_groups=round(totals['uniform']),**{k:totals[k]/n for k,n in counts.items()}))
    write('dpo_dev_progress.csv',dpo);write('grpo_training_summary.csv',grpo)


if __name__=='__main__':main()
