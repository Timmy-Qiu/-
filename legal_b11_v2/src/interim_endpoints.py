"""Read only committed panels. Keep interim summaries separate from full-matrix outputs."""
import csv,json
import numpy as np
from pack import W,digest
from score import measures,grouped_bootstrap,records,csvfile
from variants import parent_labels
from eval_citation import citation,refs
from locked_series import panel_done

def main():
    lock=json.loads((W/'configs/final_lock.json').read_text())
    for name,value in lock['code'].items():
        assert digest(W/'src'/name)==value
    for name,key in [('splits/locked_test_inputs.jsonl','input_hash'),('splits/test_gold.jsonl','gold_hash'),('results/retriever_selection.json','retriever_selection_hash'),('configs/legal_aliases.json','alias_hash')]:
        assert digest(W/name)==lock[key]
    inputs={r['id']:r for r in records(W/'splits/locked_test_inputs.jsonl')}
    gold={r['id']:r for r in records(W/'splits/test_gold.jsonl') if r['id'] in inputs}
    assert inputs.keys()==gold.keys()
    sel=json.loads((W/'results/retriever_selection.json').read_text())
    category={r['id']:r.get('category','案例') for r in records(W/'splits/source_groups.jsonl') if r['source']=='cases' and r['id'] in inputs}
    fixed=W/'splits/fixed_control_test'
    meta=json.loads((fixed/'manifest.json').read_text())
    for name,value in meta['files'].items():
        assert digest(fixed/name)==value
    answer={r['id']:citation(r['gold']) for r in records(fixed/'gold.jsonl')}
    assert len(answer)==meta['included'] and None not in answer.values()
    stats=[]; saved={}; deltas=[]; controls=[]
    for scale,stage,conditions in lock['combinations']:
        panel=W/'results/fixed_control/test'/scale/stage
        end,=panel.glob('*/complete.json')
        result=json.loads(end.read_text())
        path=end.parent/'predictions.jsonl'
        assert digest(path)==result['sha256']
        rows=list(records(path))
        assert len(rows)==len(answer)==result['n'] and {r['id'] for r in rows}==answer.keys()
        assert all(r['model_hash']==lock['model_hashes'][scale+'/'+stage] for r in rows)
        correct=sum(refs(r['prediction'])=={answer[r['id']]} for r in rows)
        assert correct==result['correct'] and correct/len(rows)==result['accuracy']
        controls.append(dict(scale=scale,stage=stage,n=len(rows),correct=correct,accuracy=correct/len(rows)))
        for cond in conditions.split(','):
            if not panel_done(lock,sel,list(inputs),scale,stage,cond):
                continue
            end,=(W/'results/test'/scale/stage/cond).glob('*/complete.json')
            rows=list(records(end.parent/'predictions.jsonl'))
            for src,metric in [('stard','strict_hit1'),('cases','citation_micro_f1')]:
                vals={};times=[]
                for r in rows:
                    if r['source']!=src:continue
                    k=r['id']
                    assert inputs[k]['source']==src and inputs[k]['group_id']==r['group_id']
                    v=measures(r,gold[k]).get(metric)
                    if v is not None:vals[k]=v
                    times.append(r['generation_seconds']+r['retrieval_seconds'])
                assert len(times)==lock['counts'][src]
                saved[scale,stage,cond,src]=vals
                num,den=np.sum(list(vals.values()),axis=0)
                stats.append(dict(scale=scale,stage=stage,condition=cond,source=src,metric=metric,n=len(vals),total=len(times),num=num,den=den,score=num/den,p95=np.quantile(times,.95)))
            print('verified',scale,stage,cond,flush=True)
    for (scale,stage,cond,src),vals in saved.items():
        for parent,bcond in [(stage,{'laws':'closed','laws_cases':'laws'}.get(cond)),(parent_labels(stage),cond)]:
            ref=saved.get((scale,parent,bcond,src))
            if ref is None:continue
            assert vals.keys()==ref.keys()
            keys=sorted(vals)
            groups=[inputs[k]['group_id'] for k in keys]
            strata=[str(min(3,len(gold[k]['gold']))) if src=='stard' else category.get(k,'案例') for k in keys]
            a,b=[np.array([d[k] for k in keys]) for d in (vals,ref)]
            lo,hi=grouped_bootstrap(a,b,groups,strata)
            delta=a[:,0].sum()/a[:,1].sum()-b[:,0].sum()/b[:,1].sum()
            deltas.append(dict(scale=scale,stage=stage,condition=cond,parent=parent,baseline=bcond,source=src,n=len(keys),groups=len(set(groups)),delta=delta,lo=lo,hi=hi))
    for name,data in [('endpoints',stats),('pairs',deltas),('fixed',controls)]:
        out=W/f'results/interim_{name}.csv'
        tmp=out.with_suffix('.part')
        csvfile(tmp,data)
        tmp.replace(out)
    lines=['# 正式测试阶段结果','',f'已核验 {len(stats)//2}/{sum(len(c.split(",")) for _,_,c in lock["combinations"])} 组自由生成。仅汇总已提交且通过散列与题号校验的整组预测。其余组合待评，冻结的模型与检索配置保持不变。','',
           'test2 为 0.8B，test3 为 4B，test1 为 27B。STARD 报严格 Hit@1，案例报关联法条 micro-F1。1,115 道案例中有 77 道的关联法条金标为空，这些题保留在时延统计中，法条指标分母为其余 1,038 道。P95 包含检索和生成，按来源全体题目计算，共享卡负载影响计时。','',
           '| 模型 | 阶段 | 条件 | 任务 | 有效题数 / 全部 | 得分 | P95 秒 |','|---|---|---|---|---:|---:|---:|']
    for r in stats:
        lines.append('| {scale} | {stage} | {condition} | {source} | {n}/{total} | {score:.2%} | {p95:.2f} |'.format(**r))
    lines+=['','## 配对变化','', '按金标条数或案件类别分层，以题组为单位配对重采样 10,000 次，每次重算指标。差值与 95% 区间以百分点表示，未校正多重比较。','',
            '| 模型 | 实验 | 对照 | 来源 | 组数 | 差值 | 95% 区间 |','|---|---|---|---|---:|---:|---:|']
    for r in deltas:
        lines.append('| {scale} | {stage} {condition} | {parent} {baseline} | {source} | {groups} | '.format(**r)+f"{100*r['delta']:+.2f} | [{100*r['lo']:+.2f}, {100*r['hi']:+.2f}] |")
    lines+=['','[首批同题配对图](../figures/interim_rag.png) · [图表数据](../results/interim_rag.csv)','','## 固定候选对照','','每题给出一条正确引用和两条干扰引用。此处只评价候选选择能力，单独列示。','','| 模型 | 阶段 | 命中 / 题数 | 准确率 |','|---|---|---:|---:|']
    lines+=['| {scale} | {stage} | {correct}/{n} | {accuracy:.2%} |'.format(**r) for r in controls]
    lines+=['','[主终点底表](../results/interim_endpoints.csv) · [配对底表](../results/interim_pairs.csv) · [固定候选底表](../results/interim_fixed.csv)']
    out=W/'reports/interim_test_zh.md'
    tmp=out.with_suffix('.part')
    tmp.write_text('\n'.join(lines)+'\n')
    tmp.replace(out)
if __name__=='__main__':main()
