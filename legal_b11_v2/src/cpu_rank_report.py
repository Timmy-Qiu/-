"""Summarize the frozen CPU retrieval comparison with paired uncertainty."""
import csv
from pack import W

CORPUS={'laws':'法规','laws_cases':'法规＋案例'}
METHOD={'bm25':'BM25','dense':'向量','hybrid':'混合','rerank':'混合后重排'}


def load():
    with (W/'results/locked_rank_cpu.csv').open() as f:
        scores=list(csv.DictReader(f))
    with (W/'results/locked_rank_cpu_paired.csv').open() as f:
        pairs=list(csv.DictReader(f))
    assert len(scores)==16 and len(pairs)==120
    return scores,pairs


def main():
    scores,pairs=load()
    data={(r['corpus'],r['method']):r for r in scores if r['subset']=='all'}
    full=[r for r in pairs if r['subset']=='all' and r['metric']=='hit@3']
    assert len(full)==6 and len(data)==8
    lines=['# STARD 正式题集的 CPU 独立检索对照','',
           '两套索引使用相同的 150 道题，查询只含题目。146 题至少有一个金标法条可在两库中找到。每次取 BM25 和向量各前 50 条，用 RRF 融合，再对混合结果前 20 条重排。按法规条款去重，案例片段不计作直接法条命中。','',
           '查询编码和重排使用 CPU 浮点 32 位计算，文档向量来自冻结的 GPU 索引。表内耗时计入各方法的前置检索步骤，未计入回答生成。共享负载会影响计时。正式生成沿用开发集锁定的向量检索前三条。','',
           '| 语料 | 方法 | Hit@3 | Recall@3 | MRR@10 | nDCG@10 | P50 秒 | P95 秒 |',
           '|---|---|---:|---:|---:|---:|---:|---:|']
    for (corpus,method),r in data.items():
        hits=round(float(r['hit@3'])*int(r['n']))
        values=' | '.join(f'{float(r[k]):.3f}' for k in ('recall@3','mrr@10','ndcg@10','p50','p95'))
        lines.append(f"| {CORPUS[corpus]} | {METHOD[method]} | {hits}/{r['n']} | {values} |")
    lines+=['','## 同题差值','',
            '按金标是否可入库分层，以题组为单位进行 10,000 次配对重采样。下表为 Hit@3 的百分点变化，区间未作多重比较校正。','',
            '| 对照 | 差值 | 95% 区间 |','|---|---:|---:|']
    for r in full:
        label=(CORPUS[r['corpus']]+'库重排相对混合检索' if r['corpus']==r['control']
               else METHOD[r['method']]+'检索加入案例')
        delta,lo,hi=[float(r[k])*100 for k in ('delta','ci_low','ci_high')]
        lines.append(f'| {label} | {delta:+.2f} | [{lo:+.2f}, {hi:+.2f}] |')
    lines+=['','加入案例后，四种检索方法的直接法条 Hit@3 点估计均下降。两套索引的重排增益区间均跨零。回答是否受益仍需结合同题生成结果判断。','',
            '[全量与可覆盖子集底表](../results/locked_rank_cpu.csv) · [逐指标配对区间](../results/locked_rank_cpu_paired.csv)']
    audit=W/'results/retrieval_device_agreement.csv'
    if audit.exists():
        with audit.open() as f:
            comparisons=list(csv.DictReader(f))
        lines+=['','## CPU 与 GPU 的逐题核对','',
                '每行统计同一组 STARD 题，前三条顺序一致的题也计入集合一致。命中一致包括两端同时未命中。','',
                '| 语料 | 方法 | 前三条顺序一致 | 前三条集合一致 | Hit@3 判定一致 |',
                '|---|---|---:|---:|---:|']
        for r in comparisons:
            n=int(r['n'])
            agree=int(r['both_hit3'])+int(r['both_miss3'])
            assert agree+int(r['cpu_only_hit3'])+int(r['gpu_only_hit3'])==n
            lines.append(f"| {CORPUS[r['corpus']]} | {METHOD[r['method']]} | {r['identical_top3_order']}/{n} | {r['identical_top3_set']}/{n} | {agree}/{n} |")
        lines+=['','[设备间逐项比对底表](../results/retrieval_device_agreement.csv)']
    (W/'reports/locked_cpu_retrieval_zh.md').write_text('\n'.join(lines)+'\n')


if __name__=='__main__':
    main()
