"""Read complete lines only, with no scoring or access to labels."""
import collections
import json
import os
from pathlib import Path


def snapshot(root,lock,now):
    with (root/'splits/locked_test_inputs.jsonl').open() as stream:
        ids={r['id']:r['source'] for r in map(json.loads,stream)}
    counts=collections.Counter(ids.values())
    items=[]
    lines=['# 正式生成耗时与剩余预算','',now,'',
           '只统计未提交完成记录的组合。按本组同来源题目已测生成秒数均值外推，样本顺序及共享卡负载会影响估计。未开始的来源耗时未知，不计入估计。生成时间不含模型加载、检索与排队。','',
           '| 尺度 | 阶段 | 条件 | 来源 | 已写入 / 总数 | 平均秒/题 | 输出 token/s | 本来源剩余 GPU 小时估计 |',
           '|---|---|---|---|---:|---:|---:|---:|']
    for scale,stage,conditions in lock['combinations']:
        for cond in conditions.split(','):
            for p in (root/'results/test'/scale/stage/cond).glob('*/predictions.jsonl'):
                if (p.parent/'complete.json').exists():
                    continue
                seconds=collections.Counter()
                tokens=collections.Counter()
                n=collections.Counter()
                seen=set()
                error=None
                with p.open('rb') as stream:
                    for raw in stream:
                        if not raw.endswith(b'\n'):
                            break
                        try:
                            row=json.loads(raw)
                            key=row['id']
                            src=ids[key]
                            if (key in seen or row['source']!=src or row['model_hash']!=lock['model_hashes'][scale+'/'+stage]
                                    or (row['scale'],row['stage'],row['condition'])!=(scale,stage,cond)):
                                raise ValueError()
                            seconds[src]+=row['generation_seconds']
                            tokens[src]+=row['output_tokens']
                            n[src]+=1
                            seen.add(key)
                        except (ValueError,KeyError,TypeError):
                            error='日志校验失败'
                            break
                items.append(dict(scale=scale,stage=stage,condition=cond,count=len(seen),error=error))
                for src,count in n.items():
                    avg=seconds[src]/count
                    rate=tokens[src]/seconds[src] if seconds[src] else float('nan')
                    lines.append(f'| {scale} | {stage} | {cond} | {src} | {count}/{counts[src]} | {avg:.2f} | {rate:.2f} | {avg*(counts[src]-count)/3600:.2f} |')
    dest=root/'reports/eval_budget.md'
    tmp=dest.with_suffix(f'.{os.getpid()}.part')
    tmp.write_text('\n'.join(lines)+'\n')
    tmp.replace(dest)
    return items
