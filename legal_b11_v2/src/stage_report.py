import csv,collections,datetime,json
import numpy as np
from laws import W
from prepare import cite
from reward import citation
from unify import records
def main():
    gold={r['id']:{citation(cite(v)) for v in r['gold']} for r in records(W/'splits/stard_development.jsonl') if r['split']=='dev'}
    metrics=[]
    for scale in ['test2','test3','test1']:
        pairs={}
        for condition in ['closed','laws','laws_cases']:
            for end in (W/'results/dev'/scale/'base'/condition).glob('*/complete.json'):
                if json.loads(end.read_text())['n']!=12:continue
                preds=list(records(end.parent/'predictions.jsonl'))
                x={p['id']:int(bool(c:=citation(p['prediction'])) and c in gold[p['id']]) for p in preds}
                pairs[condition]=x
                ts=[p['generation_seconds']+p['retrieval_seconds'] for p in preds]
                metrics.append(dict(scale=scale,stage='base',condition=condition,n=len(x),hits=sum(x.values()),p95=float(np.quantile(ts,.95))))
        for r in [m for m in metrics if m['scale']==scale]:
            other='closed' if r['condition']=='laws' else 'laws' if r['condition']=='laws_cases' else None
            if other in pairs:
                a=pairs[r['condition']];b=pairs[other];assert a.keys()==b.keys()
                v=np.array([a[i]-b[i] for i in a]);ci=np.quantile(np.random.default_rng(7).choice(v,(10000,len(v))).mean(1),[.025,.975]);r.update(delta=v.mean(),ci=list(ci))
    (W/'results/pilot_scales.json').write_text(json.dumps(metrics,indent=2))
    source=json.loads((W/'manifests/groups.json').read_text());audit=json.loads((W/'manifests/leakage_audit.json').read_text());w=json.loads((W/'manifests/word_import.json').read_text())
    text='# 中文法律模型阶段报告\n\n截至 '+datetime.datetime.now(datetime.UTC).isoformat(timespec='minutes')+'。本报告使用开发集。正式测试结果将在锁定组合完成评测后另行报告。\n\n## 同题开闭卷\n\n12 道 STARD 开发题，各基座使用同一问题、系统提示和 greedy 解码。严格命中要求输出完整法名和条号，且匹配至少一个金标。表中括号为组内同题重采样 10,000 次所得的区间。\n\n| 尺度 | 条件 | 严格命中 | 相对上一条件的差及 95% 区间（百分点） | 总时延 P95（秒） |\n|---|---|---:|---:|---:|\n'
    for r in metrics:
        delta='—' if 'ci' not in r else f"{100*r['delta']:+.1f} [{100*r['ci'][0]:+.1f}, {100*r['ci'][1]:+.1f}]"
        text+=f"| {dict(test2='0.8B',test3='4B',test1='27B')[r['scale']]} | {r['condition']} | {r['hits']} / {r['n']} | {delta} | {r['p95']:.2f} |\n"
    text+='\n## 检索开发实验\n\n64 题的法条直接检索中，新增 Word 前后 BM25 Hit@1 均为 10/64。加入训练案例后，Hit@3 从 17/64 变为 16/64。案例相关证据按案例命中计，不计为直接法条命中。\n\n'
    text+=f'## 数据与训练\n\n本地 Word 输入 {w["valid"]} 份。人民法院替代快照完成 5,580 件 SHA-256 校验。按案分组及跨源排除后，留出 {source["counts"]["cases/test/eval"]} 个测试案例，开发组 {source["counts"]["cases/dev/eval"]} 个。法条加案例索引仅含训练案例的要旨和关联法条。\n\n'
    text+='| 来源 | 主混合指令数（长度筛选前） |\n|---|---:|\n'+''.join(f'| {k} | {n:,} |\n' for k,n in audit['main_sft'].items())
    text+='\n两个尺度使用相同的 SFT 输入和监督序列。20,000 条中有 1,161 条超过长度预算，最终保留 18,839 条，监督目标 2,836,953 个 token。已开训的正式作业和断点见[实时状态](../STATUS.md)。\n\n'
    if (W/'results/ppl_paired_dev.csv').exists():
        text+='## CPT 后的开发集困惑度\n\n同一分词器、同一批文档与截断规则。区间按文档配对重采样 10,000 次，逐次按有效 token 重新加权。较低 PPL 表示对该批文本有更高预测概率。\n\n| 尺度 | 来源 | 文档 | 目标 token | 基座 PPL | CPT PPL | 差值及 95% 区间 |\n|---|---|---:|---:|---:|---:|---|\n'
        for r in csv.DictReader((W/'results/ppl_paired_dev.csv').open()):
            text+=f"| {r['scale']} | {r['source']} | {r['n']} | {r['targets']} | {float(r['base']):.2f} | {float(r['cpt']):.2f} | {float(r['delta']):+.2f} [{float(r['ci_low']):+.2f}, {float(r['ci_high']):+.2f}] |\n"
        text+='\n'
    panel=W/'results/full_dev_panel.csv'
    if panel.exists() and (W/'results/full_dev_latency_paired.csv').exists():
        text+='## 完整 STARD 开发集的命中与耗时\n\n共享 GPU 上逐题计时。耗时为当题检索实测时间与模型生成时间之和，包括生成调用中的预填充，不计加载模型、提示构造和读取缓存。单位为秒。\n\n| 尺度 | 阶段 | 条件 | 命中 / 题数 | P95 |\n|---|---|---|---:|---:|\n'
        for r in csv.DictReader(panel.open()):
            text+=f"| {r['scale']} | {r['stage']} | {r['condition']} | {r['strict_hits']} / {r['n']} | {float(r['p95_seconds']):.3f} |\n"
        text+='\n区间按题组在金标数量分层内配对重采样 10,000 次，每次分别重算两个条件的 P95 后相减。区间反映题目抽样变化，共享卡的负载波动仍会影响计时。\n\n[逐项耗时](../results/full_dev_latency.csv) · [P95 配对差值](../results/full_dev_latency_paired.csv) · [逐条件命中](../results/full_dev_panel.csv)\n\n'
    text+='## 复核\n\n[逐尺度底表](../results/pilot_scales.json) · [Word 对照](word_source_zh.md) · [案例检索配对底表](../results/bm25_cases_paired_dev.csv) · [浏览器验收](dashboard_check.json) · [复现说明](reproduce.md)\n'
    (W/'reports/progress_zh.md').write_text(text)
if __name__=='__main__':main()
