from training_paths import training_files, stage_name
import json,math,time
from pathlib import Path
import numpy as np
from laws import W
def main():
    rows=[];speed=json.loads((W/'benchmark/speed.json').read_text())['runs'][0]
    rows.append(f'| 0.8B | 5M 法规 CPT | 1 个预热后计时步 | {speed["tokens_per_second"]:.0f} 输入 token/s | {5e6/speed["tokens_per_second"]/3600:.2f} |')
    for f in training_files('events.jsonl'):
        events=[json.loads(l) for l in f.open()];steps=next((r['steps'] for r in events if 'steps' in r),0)
        measured=[r for r in events if 'seconds' in r and r.get('step',0)>2]
        if not measured:continue
        t=np.median([r['seconds'] for r in measured]);parent=json.loads((f.parent/'parent.json').read_text());key=(parent['scale'],stage_name(parent))
        rows.append(f'| {key[0]} | {key[1]} | {len(measured)} 个优化器步 | {t:.2f} 秒/步 | {t*steps/3600:.2f} |')
    text='# 计算预算（动态估算）\n\nGPU 小时按已测吞吐或优化器步耗时的中位数外推，不含模型加载、首次内核编译、额外开发评测和等待空卡的时间。实际耗时随共享负载变化。\n\n| 尺度 | 阶段 | 测量范围 | 实测吞吐 | 预计计算 GPU 小时 |\n|---|---|---|---|---:|\n'+'\n'.join(rows)+'\n'
    (W/'reports/budget.md').write_text(text)
if __name__=='__main__':main()
