"""Generate the comparison table and Chinese report from completed outputs only."""
import csv,json,statistics
from pathlib import Path
from common import ROOT
from paired import contrasts
from uncertainty import write_intervals

def read(p):
    return json.loads(p.read_text()) if p.exists() else {}
res=ROOT/'results'
test=read(res/'test_metrics.json')
val=read(res/'val_metrics.json')
winner=read(res/'validation_winner.json').get('winner')
model_size=sum(f.stat().st_size for f in (ROOT/'models/Qwen3.5-27B').glob('*.safetensors'))
stages={}
for s in ('sft','cpt','cpt_sft','dpo'):
    d=ROOT/'checkpoints'/s
    info=read(d/'complete.json')
    if info:
        info['adapter_bytes']=sum(p.stat().st_size for p in (d/info['snapshot']).glob('adapter*'))
        stages[s]=info
labels={'base':'基座','base+rag':'基座 + RAG','sft':'SFT','cpt_sft':'CPT + SFT','dpo':'SFT + DPO',(winner or 'best')+'+rag':'验证优胜者 + RAG'}
table=[]
for method,label in labels.items():
    key=method.split('+')[0]
    s=stages.get(key,{})
    metrics=test.get(method,{})
    table.append(dict(method=method,label=label,status='已运行' if metrics else '未运行',stage_gpu_hours=s['seconds']/3600 if s else 0 if key=='base' else None,chain_gpu_hours=s['chain_seconds']/3600 if s else 0 if key=='base' else None,chain_train_tokens=(s.get('tokens',0)+stages.get({'dpo':'sft','cpt_sft':'cpt'}.get(key,''),{}).get('tokens',0)) if s else 0 if key=='base' else None,stage_peak_gib=s.get('peak_gib'),adapter_bytes=s.get('adapter_bytes'),**metrics))
cols=list(dict.fromkeys(k for row in table for k in row))
with (res/'comparison.csv').open('w') as f:
    w=csv.DictWriter(f,cols)
    w.writeheader()
    w.writerows(table)
(res/'comparison.json').write_text(json.dumps(table,ensure_ascii=False,indent=2))
def fmt(x):
    return '—' if x is None else f'{x:.3f}'
lines=['# 中文法规查询实验报告','','领域任务是根据标题查询法规资料快照。数据和评估范围见 [数据卡](数据卡.md)，配置、选择规则与硬件约束见 [实验计划](实验计划.md)。','','| 方法 | 状态 | 法规 EM | 拒答 EM | 算术 EM | 宏平均 | 完整链 GPU 小时 | 平均延迟（秒） |','|---|---|---:|---:|---:|---:|---:|---:|']
for r in table:
    lines.append('| '+' | '.join([r['label'],r['status']]+[fmt(r.get(k)) for k in ('domain','unknown','general','macro','chain_gpu_hours','mean_latency')])+' |')
lines+=['','## 训练与存储成本','','| 阶段 | 更新步数 | 训练输入 token | 参考前向 token | 阶段 GPU 小时 | 峰值分配 GiB | 最终适配器 MiB |','|---|---:|---:|---:|---:|---:|---:|']
for k,s in stages.items():
    lines.append('| '+' | '.join(map(str,[k,s['step'],s['tokens'],s.get('reference_tokens',0),fmt(s['seconds']/3600),fmt(s['peak_gib']),fmt(s['adapter_bytes']/2**20)]))+' |')
lines+=['','GPU 小时按单卡阶段墙钟时间计算，包含载入、保存和 DPO 参考前向。完整链成本加回上游训练，共享 SFT 的增量支出可从阶段表读取。峰值为 PyTorch 分配显存，驱动保留及其他进程的占用另计。开发与 smoke 支出单列，统计正式训练预算时按方法链核算。']
smokes={s:read(ROOT/'checkpoints'/('smoke_'+s)/'complete.json') for s in ['sft','cpt','cpt_sft','dpo']}
if any(smokes.values()):
    lines+=['','四阶段 smoke 合计 %.4f 单卡小时。'% (sum(x.get('seconds',0.) for x in smokes.values())/3600)]
if test:
    write_intervals(res)
    lines+=['',f'校验后的原始权重占 {model_size/2**30:.2f} GiB。验证集按三类宏平均选择 {winner}。','','## 收益与代价','']
    for a,b in [('sft','base'),('cpt_sft','sft'),('dpo','sft'),('base+rag','base'),(winner+'+rag',winner),(winner+'+rag','base+rag')]:
        delta=test[a]['macro']-test[b]['macro']
        latency=test[a]['mean_latency']-test[b]['mean_latency']
        lines.append(f'- {labels[a]} 相对 {labels[b]} 的测试宏平均变化 {delta:+.3f}，单题平均延迟变化 {latency:+.2f} 秒。')
    paired=contrasts(res,winner)
    (res/'paired_contrasts.json').write_text(json.dumps(paired,indent=2))
    lines+=['','| 配对差值 | 宏平均差 | 分层 bootstrap 95% 区间 |','|---|---:|---:|']
    for c in paired:
        lines.append(f"| {labels[c['method']]} 相对 {labels[c['comparator']]} | {c['macro_delta']:+.3f} | [{c['low']:+.3f}, {c['high']:+.3f}] |")
    best=max(test,key=lambda k:test[k]['macro'])
    lines+=['',f'测试表中最高宏平均出现在 {labels[best]}。最终部署选择应同时考虑上述延迟、训练支出和三类分项，尤其是可回答题上的过度拒答。','',
    '## 检索、拒答与失败案例','','| 方法 | 不可回答非拒答率 | 可回答过拒率 | 召回 | 引用正确率 | 证据支持率 | 生成 token/s |','|---|---:|---:|---:|---:|---:|---:|']
    for k,t in test.items():
        lines.append('| '+' | '.join([labels[k]]+[fmt(t.get(x)) for x in ['unknown_nonrefusal','overrefusal','source_recall','citation_accuracy','evidence_supported','tokens_per_second']])+' |')
    for k in test:
        recs=[json.loads(s) for s in (res/('test_'+k+'.jsonl')).read_text().splitlines()]
        fail=next((x for x in recs if not x['correct']),None)
        if fail:
            cause='已召回正确来源，生成或格式有误' if fail['retrieved'] else '未召回正确来源' if fail['sources'] and fail['kind']=='domain' else '短答案与参考不符'
            lines+=['',f"**{labels[k]}**　{fail['id']}，{cause}。题目“{fail['prompt']}”；标准答案“{fail['answer']}”；模型输出“{fail['output'][:180]}”。"]
else:
    lines+=['','完整模型评估尚未完成，表内缺失项无实测值。现阶段无法判断各方法收益、训练与检索的互补性或部署优胜者。']
lines+=['','## 解释范围','','本实验覆盖少量法规快照元数据和格式明确的拒答，检索问题带有完整标题。通用任务仅含加法。模型在预训练中可能接触过公开法规。验证集很小，单次种子和共享卡负载也会影响排序和延迟。逐题预测与分层 bootstrap 区间保存在 results 目录。']
if test and (ROOT/'reports/结果解读.md').exists():
    lines[2:2]=(ROOT/'reports/结果解读.md').read_text().splitlines()[2:]+['']
(ROOT/'reports/实验报告.md').write_text('\n'.join(lines)+'\n')
