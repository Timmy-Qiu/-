"""Plot only observed retrieval scores and their frozen paired contrasts."""
import csv
import json

import matplotlib.pyplot as plt
import numpy as np

from laws import W


def add(save):
    dev = W / 'results/rerank_cpu_dev_summary.json'
    if dev.exists():
        data = json.loads(dev.read_text())
        fig, ax = plt.subplots(figsize=(6.5, 4))
        rows = []
        for method, label in [('bm25','BM25'), ('reranked','BM25 前 20 条重排')]:
            ks = [1,3,5,10]
            values = [data[method][f'recall@{k}'] for k in ks]
            rows.extend(dict(method=method, k=k, recall=v, n=data['n']) for k,v in zip(ks,values))
            ax.plot(ks, values, '.-', label=label)
        ax.set(xticks=ks, xlabel='检索深度 k', ylabel='平均 Recall@k', title=f'完整法规索引 · {data["n"]} 道 STARD 开发题')
        ax.legend()
        save(fig, '04_dev_reranking', rows)
    paths = [W / f'results/retrieval_test_{c}.json' for c in ['laws','laws_cases']]
    if all(p.exists() for p in paths):
        fig, axes = plt.subplots(1, 2, figsize=(11, 4), sharey=True)
        rows = []
        for ax, p, corpus in zip(axes, paths, ['法规','法规与案例']):
            for method, entry in json.loads(p.read_text())['methods'].items():
                ks = [1,3,5,10]
                vals = [entry['all'][f'recall@{k}'] for k in ks]
                ax.plot(ks, vals, '.-', label=method)
                rows.extend(dict(corpus=corpus, method=method, k=k, recall=v, n=entry['n']) for k,v in zip(ks,vals))
                ax.set_title(f'{corpus} · STARD 测试 n={entry["n"]}')
            ax.set(xticks=ks, xlabel='检索深度 k', ylabel='平均 Recall@k');ax.legend()
        save(fig, '04_final_retrieval', rows)
    delta = W / 'results/paired_delta.csv'
    if delta.exists():
        rows = [r for r in csv.DictReader(delta.open()) if r['metric']=='strict_hit1' and r['task']=='stard' and r['ci_low'] and r['condition']=='closed' and '@' not in r['stage']]
        if rows:
            fig, ax = plt.subplots(figsize=(8, max(4,len(rows)*.35)))
            ax.axvline(0, color='gray', lw=1)
            for i,r in enumerate(rows):
                ax.plot([100*float(r['ci_low']),100*float(r['ci_high'])],[i,i],color='#277875')
                ax.plot(100*float(r['delta']),i,'o',color='#184849')
            ax.set(yticks=range(len(rows)), yticklabels=[f"{r['scale']} {r['stage']} − {r['baseline']}" for r in rows],
                   xlabel='严格引用命中率差（百分点），95% 配对区间',title=f'闭卷训练对照 · STARD 测试 n={rows[0]["n"]}')
            save(fig, '05_final_paired', rows)
    path = W / 'results/citation_errors.csv'
    if path.exists():
        rows = [r for r in csv.DictReader(path.open()) if r['stage']=='base' and r['source']=='stard' and r['category'] in ('金标未见于可见片段','金标可见但未引用','明确拒答') and r['condition']!='closed']
        if rows:
            fig, ax = plt.subplots(figsize=(9,4))
            labels = sorted({(r['scale'],r['condition']) for r in rows})
            for i,cat in enumerate(sorted({r['category'] for r in rows})):
                vals = {(r['scale'],r['condition']):int(r['count']) for r in rows if r['category']==cat}
                ax.bar(np.arange(len(labels))+(i-1)*.25,[vals[k] for k in labels],.25,label=cat)
            ax.set(xticks=np.arange(len(labels)),xticklabels=['\n'.join(k) for k in labels],ylabel='题数',title='基座开卷引用错误 · STARD 测试')
            ax.legend(fontsize=8)
            save(fig, '06_final_citation_errors', rows)
    metric_file=W/'results/metrics.csv'
    cost_file=W/'results/cost.csv'
    train_file=W/'results/training_cost.csv'
    if metric_file.exists() and cost_file.exists() and train_file.exists():
        from variants import decode
        train=list(csv.DictReader(train_file.open()))
        latency={(r['scale'],r['stage'],r['condition']):float(r['p95']) for r in csv.DictReader(cost_file.open()) if r['metric']=='total_seconds'}
        rows=[]
        for r in csv.DictReader(metric_file.open()):
            key=(r['scale'],r['stage'],r['condition'])
            if r['task']!='stard' or r['metric']!='strict_hit1' or not r['value'] or key not in latency:
                continue
            stage,seed,recipe=decode(r['stage'])
            if stage in ('sft','cpt_sft') and recipe is None:
                recipe='mix20k'
            matches=[t for t in train if (t['scale'],t['stage'],int(t['seed']))==(r['scale'],stage,seed) and
                     (recipe is None or t['recipe']==recipe) and t['status']=='DONE']
            hours=float(matches[0]['update_hours']) if len(matches)==1 else 0. if stage=='base' else None
            rows.append(dict(scale=r['scale'],stage=r['stage'],condition=r['condition'],value=float(r['value']),
                n=r['n'],overall_p95_seconds=latency[key],stage_update_hours=hours))
        if rows:
            fig,axes=plt.subplots(1,2,figsize=(12,5))
            for scale,marker in [('test2','o'),('test3','^'),('test1','s')]:
                pool=[r for r in rows if r['scale']==scale]
                if not pool:continue
                axes[0].scatter([r['overall_p95_seconds'] for r in pool],[r['value'] for r in pool],label=scale,marker=marker)
                subset=[r for r in pool if r['stage_update_hours'] is not None and r['condition']=='closed']
                if subset:axes[1].scatter([r['stage_update_hours'] for r in subset],[r['value'] for r in subset],label=scale,marker=marker)
            axes[0].set(xlabel='全部任务端到端 P95（秒）',ylabel='STARD 严格引用命中率',title='检索与生成延迟')
            axes[1].set(xlabel='当前阶段优化器步累计耗时（GPU 小时）',ylabel='闭卷 STARD 严格引用命中率',title='新增训练计算量')
            for ax in axes:ax.legend()
            save(fig,'08_final_cost',rows)
