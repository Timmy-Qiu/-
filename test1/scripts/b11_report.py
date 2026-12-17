"""Summarize measured B11 outcomes and paired changes on the frozen test questions."""
import csv
import json
from pathlib import Path

root=Path(__file__).resolve().parents[1]
out=root/'results/b11'
read=lambda path:json.loads(path.read_text())
stages=read(out/'training.json')
selection=read(out/'selection.json')
winner=selection['winner']
with (out/'comparison.csv').open() as f:
    table=list(csv.DictReader(f))
test=read(root/'data/b11/test.json')
methods={}
for row in table:
    predictions=read(out/('test_'+row['method']+'.json'))
    assert [r['id'] for r in predictions]==[q['id'] for q in test]
    methods[row['method']]=predictions
def count(rows,category,field='correct'):
    group=[r for r in rows if r['kind']==category]
    return f"{sum(r[field] for r in group)}/{len(group)}"
labels={'base':'基座','base+rag':'基座 + RAG','sft':'SFT','cpt_sft':'CPT → SFT','dpo':'SFT → DPO',winner+'+rag':'验证优胜者 + RAG'}
lines=['# B11 法律垂类模型单卡对照','',
       '本轮使用同一个 Qwen3.5-27B 4-bit NF4 基座、相同留出集和一张 RTX 6000D。三条训练链各分配 60 秒；DPO 与纯 SFT 共享前半段。','',
       '## 测试结果','',
       '| 方法 | 法条引用答对 | 通用算术答对 | 资料不足严格拒答 | 给出具体日期 | 三类宏平均 | 训练链 GPU 小时 | 测试用时（秒） |',
       '|---|---:|---:|---:|---:|---:|---:|---:|']
for row in table:
    m=row['method']; records=methods[m]
    lines.append(f"| {labels[m]} | {count(records,'domain')} | {count(records,'general')} | {count(records,'unknown')} | {count(records,'unknown','invented_date')} | {float(row['macro']):.1%} | {float(row['train_gpu_hours']):.5f} | {float(row['eval_seconds']):.1f} |")
lines+=['','## 验证选模与配对比较','',
        '验证集三类宏平均为'+ '、'.join(f"{labels[m]} {v['macro']:.1%}" for m,v in selection['validation'].items())+f"。按预定顺序选中 {labels[winner]}。测试阶段将该适配器与同一套全国人大、STARD 检索索引组合。",'']
for a,b in [('base','base+rag'),(winner,winner+'+rag'),('base+rag',winner+'+rag')]:
    pair=[(x['correct'],y['correct']) for x,y in zip(methods[a],methods[b]) if x['kind']=='domain']
    lines.append(f"- {labels[a]} 与 {labels[b]} 在同一批 32 道领域题上逐题比较，后者新增答对 {sum(y and not x for x,y in pair)} 道，原本答对而后答错 {sum(x and not y for x,y in pair)} 道。")
lines+=['','## 逐阶段成本','','| 阶段 | 优化步数 | 处理 token | 单卡训练秒数 | 保存秒数 | 峰值显存 GiB |','|---|---:|---:|---:|---:|---:|']
for n,s in stages['stages'].items():
    lines.append(f"| {n} | {s['steps']} | {s['tokens']} | {s['seconds']:.2f} | {s['save_seconds']:.2f} | {s['peak_gib']:.2f} |")
lines+=['',f"训练共用的首次模型加载与低比特训练准备耗时 {stages['load_seconds']:.1f} 秒。DPO 计入固定参考模型前向。各阶段在计时到点后完成当前更新，因此实际链用时略有不同。测试时间含批量生成及 RAG 检索，不含加载模型。",'',
        '领域指标要求从真实咨询生成一个标注的法名和条号。法条同义名称和多余解释会影响严格匹配。12 道算术和 12 道缺资料题只能揭示这两类任务中的变化；具体日期出现率只度量这一类可观察的编造。单次短预算训练无法推断更长训练或换种子后的排序。','',
        '复现时在项目根目录选择一张 GPU，依次运行以下命令。训练按时间停止，主机负载会影响边界步数。','',
        '```bash','export CUDA_VISIBLE_DEVICES=0 HF_HUB_OFFLINE=1 TRITON_CACHE_DIR="$PWD/cache/triton"','.venv/bin/python scripts/b11.py train','.venv/bin/python scripts/b11.py eval','python3 scripts/b11_report.py','```','',
        '[实验配置](../configs/b11.json) · [数据卡](../data/b11/数据卡.md) · [冻结测试集](../data/b11/test.json) · [六组结果](../results/b11/comparison.csv) · [验证选模](../results/b11/selection.json)']
(root/'reports/B11训练与验证.md').write_text('\n'.join(lines)+'\n')
