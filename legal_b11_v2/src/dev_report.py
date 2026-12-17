from pathlib import Path
import csv,json,html
import numpy as np
from laws import W
from reward import citation
from prepare import cite
def main():
    gold={r['id']:{citation(cite(s)) for s in r['gold']} for l in (W/'splits/stard_development.jsonl').open() if (r:=json.loads(l))['split']=='dev'}
    base=W/'results/dev/test2/base';items={}
    for cond in ['closed','laws']:
        for c in (base/cond).glob('*/complete.json'):
            if json.loads(c.read_text())['n']!=12:continue
            items[cond]={r['id']:r for l in (c.parent/'predictions.jsonl').open() if (r:=json.loads(l))}
    assert items['closed'].keys()==items['laws'].keys()
    rows=[]
    for id in items['closed']:
        r={'id':id}
        for cond,d in items.items():
            p=d[id];cit=citation(p['prediction']);r[cond+'_hit']=int(bool(cit) and cit in gold[id])
            r[cond+'_seconds']=p['generation_seconds']+p['retrieval_seconds'];r[cond+'_tokens']=p['output_tokens']
        rows.append(r)
    with (W/'results/dev_pilot_paired.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=rows[0]);w.writeheader();w.writerows(rows)
    dif=np.array([r['laws_hit']-r['closed_hit'] for r in rows]);rng=np.random.default_rng(7);ci=np.quantile(rng.choice(dif,(10000,len(rows))).mean(1),[.025,.975])
    stats={c:dict(hits=sum(r[c+'_hit'] for r in rows),p50=float(np.median([r[c+'_seconds'] for r in rows])),p95=float(np.quantile([r[c+'_seconds'] for r in rows],.95))) for c in items}
    summary=dict(n=len(rows),delta=dif.mean(),lo=ci[0],hi=ci[1],conditions=stats,split='dev_pilot',seed=7)
    (W/'results/dev_pilot_summary.json').write_text(json.dumps(summary,indent=2))
    fmt=lambda c:f"{stats[c]['hits']} / {len(rows)} | {stats[c]['p50']:.2f} | {stats[c]['p95']:.2f}"
    word=json.loads((W/'manifests/word_import.json').read_text());idx=json.loads((W/'manifests/bm25_word.json').read_text())
    text=f"""# 法规补充与 0.8B 开发集实测

本轮在同一张共享 RTX 6000D 上使用 Qwen3.5-0.8B 基座，对 12 道 STARD 开发题逐题生成闭卷和开卷答案。严格命中要求整段输出能解析为一条《法名》第X条，且匹配该题任一金标。开卷条件使用 BM25 前三段。每题使用 greedy 解码，最多输出 96 个 token。

| 条件 | 严格命中 | 总时延 P50（秒） | 总时延 P95（秒） |
|---|---:|---:|---:|
| 闭卷 | {fmt('closed')} |
| 法规开卷 | {fmt('laws')} |

开卷相对闭卷的命中率差为 {100*dif.mean():.1f} 个百分点，按同题配对重采样 10,000 次的 95% 区间为 [{100*ci[0]:.1f}, {100*ci[1]:.1f}]。时延包含检索和生成，另一次模型预热不计入。12 题仅供开发检查；主测试仍待矩阵锁定。

## 新增人大法规

从用户提供的 5 个批量包和一个 DOCX 核验 {word['valid']} 份正文。与已有 Parquet 逐标题、日期和正文比对，有 {word['classes']['exact_parquet']} 份正文字面规范化后相同。其余 {word['index_supplement']} 份包括新标题和修订版本，新增 {idx['added_chunks']:,} 个检索段，索引总数 {idx['documents']:,}。本轮 5M token 法规 CPT 的已冻结输入继续沿用原版本，Word 补充用于已标版本的开卷条件。

## 核验文件

[逐题配对底表](../results/dev_pilot_paired.csv) · [Word 校验清单](../manifests/word_import.json) · [补充索引散列](../manifests/bm25_word.json)
"""
    (W/'reports/word_dev_zh.md').write_text(text)
if __name__=='__main__':main()
