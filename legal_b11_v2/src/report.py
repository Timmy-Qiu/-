"""Construct the Chinese report from locked paired estimates, without copying case texts."""
from training_paths import training_files, stage_name
import csv,json,tarfile
from pathlib import Path
from pack import W,digest
def table(headers,rows):
    return '| '+' | '.join(headers)+' |\n|'+'|'.join(['---']*len(headers))+'|\n'+''.join('| '+' | '.join(map(str,r))+' |\n' for r in rows)
def main():
    metrics=list(csv.DictReader((W/'results/metrics.csv').open()));diff=list(csv.DictReader((W/'results/paired_delta.csv').open()));cost=list(csv.DictReader((W/'results/cost.csv').open()));lock=json.loads((W/'configs/final_lock.json').read_text());assert metrics and diff
    sources=json.loads((W/'manifests/groups.json').read_text());mix=json.loads((W/'manifests/leakage_audit.json').read_text());audit=json.loads((W/'manifests/preference_freeze.json').read_text());word=json.loads((W/'manifests/word_import.json').read_text())
    main=[r for r in metrics if (r['task'],r['metric']) in [('stard','strict_hit1'),('cases','citation_micro_f1')]]
    p=[r for r in diff if (r['task'],r['metric']) in [('stard','strict_hit1'),('cases','citation_micro_f1'),('CMMLU','accuracy')]]
    summary=[(r['scale'],r['stage'],r['condition'],r['task'],r['n'],r['denominator'],f"{float(r['value']):.4f}" if r['value'] else 'NA') for r in main]
    contrast=[(r['scale'],r['stage']+' '+r['condition'],r['baseline']+' '+r['baseline_condition'],r['task'],r['n'],f"{float(r['delta']):+.4f}",f"[{float(r['ci_low']):+.4f}, {float(r['ci_high']):+.4f}]") for r in p if r['ci_low']]
    models=[]
    for c in training_files('complete.json'):
        end=json.loads(c.read_text());pa=json.loads((c.parent/'parent.json').read_text())
        models.append((pa['scale'],stage_name(pa),pa['seed'],end['steps'],end.get('targets','见生成日志'),c.parent.name))
    perf=[(r['scale'],r['stage'],r['condition'],r['n'],f"{float(r['p50']):.3f}",f"{float(r['p95']):.3f}") for r in cost if r['metric']=='total_seconds']
    text='# 中文法律模型训练和检索对照实验\n\n'
    text+='本研究比较 CPT、直接 SFT、CPT 后 SFT，以及从同一父适配器出发的偏好优化和组相对强化学习。主要终点分别为 STARD 自由引用严格命中率和留出案例引用 micro-F1。每项结果的有效分母单列。\n\n## 数据与冻结\n\n'
    text+=f'冻结案例测试组 {sources["counts"]["cases/test/eval"]} 个，训练案例与留出组交集为零。公开法条单独建库，本地用户导出的 {word["valid"]} 份正文经过版本核对。SFT 混合池含 {sum(mix["main_sft"].values())} 条。DPO 偏好池含 {audit["counts"]["case_pairs"]} 对案例引用和 {audit["counts"]["cail_pairs"]} 对 CAIL 联合预测样本。按输入谱系与近重复排除后冻结样本，测试 gold 与输入分别存放。数据源和适用范围见 [清单](../manifests/sources.jsonl)。\n\n'
    with (W/'results/sft_token_breakdown.csv').open() as f:
        source_targets=list(csv.DictReader(f))
    target_total=sum(int(r['targets']) for r in source_targets)
    text+='### 混合 SFT 监督量\n\n下表从冻结训练序列逐条统计回答和结束符。每个有效标签只计一次。\n\n'+table(
        ['来源','候选条数','实际训练条数','长度超限排除','有效监督 token','监督 token 占比'],
        [(r['source'],r['available'],r['accepted'],r['overlength'],r['targets'],f"{100*int(r['targets'])/target_total:.2f}%") for r in source_targets])+'\n'
    text+='## 实际训练\n\n'+table(['尺度','阶段','种子','优化器步','有效监督 token','运行编号'],models)
    text+='\n基座采用 NF4 双量化、BF16 计算和语言自注意力 Q/V 的秩 8 LoRA。SFT 仅监督回答及结束符。CPT 后 SFT 重置优化器，同尺度直接 SFT 使用相同的样本流。DPO 参考策略与 GRPO 参考策略均从同一父适配器取得。\n\n## 主要终点\n\n'+table(['尺度','阶段','条件','任务','题数','指标分母','指标'],summary)
    text+='\n## 同题配对差值\n\n按任务分别以案件组为单位重采样 10,000 次，F1 在每次抽样里从 TP、FP、FN 重算。区间跨零的组合保留其不确定性。\n\n'+table(['尺度','实验条件','参照条件','任务','题数','差值','95% 区间'],contrast)
    text+='\n## 成本\n\n端到端延迟含检索和生成，单位为秒。各模型运行在共享 GPU 上。\n\n'+table(['尺度','阶段','条件','题数','P50','P95'],perf)
    text+='\n## 局限与复现\n\nCAIL 的 fact 仅含案情。合成问答反映特定数据风格。历史语料与基座预训练的重叠无法完全证明。STARD 的测试集从官方训练区排除历史题后自建留出。案例采用 5,580 件替代版本。种子间方差须有多次独立训练才可估计。受限数据和权重保存在本地。\n\n'+f'本次锁定 {len(lock["combinations"])} 个尺度与阶段组合。未进入本次锁定的组合见 [矩阵](../configs/final_lock.json)。[复现命令](reproduce.md) · [逐指标表](../results/metrics.csv) · [离线仪表盘](dashboard.html)\n'
    with (W/'results/dpo_dev_progress.csv').open() as stream:
        last={}
        for r in csv.DictReader(stream):
            key=(r['scale'],r['run'])
            if key not in last or int(r['step'])>int(last[key]['step']):last[key]=r
    text+='\n## 偏好与强化学习诊断\n\nDPO 胜率取自留出的 CAIL 成对答案。margin 为相对冻结父策略的对数概率差乘以 beta。\n\n'+table(['尺度','步','训练对数','开发胜数 / 对数','平均 margin'],[(r['scale'],r['step'],r['train_pairs'],r['wins']+' / '+r['dev_pairs'],round(float(r['margin']),4)) for r in last.values()])
    with (W/'results/dpo_length_summary.csv').open() as stream:
        lengths=list(csv.DictReader(stream))
    text+='\n采用各尺度实际分词器复查 DPO 回答长度。末尾结束符按训练代码计入。\n\n'+table(['尺度','数据','有效对数','字符等长对数','token 等长对数'],[(r['scale'],r['split'],r['n'],r['equal_characters'],r['equal_tokens']) for r in lengths])
    with (W/'results/grpo_training_summary.csv').open() as stream:
        obs=list(csv.DictReader(stream))
    text+='\nGRPO 引用命中取自训练期间每题四个在线采样，按实际引用样本加权。同奖组为四个回答取得相同奖励的题组。\n\n'+table(['尺度','分支','采样数','正确引用 / 引用采样','同奖组 / 题组'],[(r['scale'],r['stage'],r['samples'],r['exact_citations']+' / '+r['citation_samples'],r['uniform_groups']+' / '+r['prompts']) for r in obs])
    seed_rows=[r for r in csv.DictReader((W/'results/training_seed_summary.csv').open()) if r['condition']=='closed' and r['metric']=='strict_hit1']
    text+='\n## 训练种子敏感性\n\n'+table(['尺度','阶段','种子','平均严格命中率','样本标准差'],[(r['scale'],r['stage'],r['seeds'],r['mean'],r['sample_std'] or 'NA（单种子）') for r in seed_rows])
    with (W/'results/dev_seed_nll_summary.csv').open() as stream:
        paired=[r for r in csv.DictReader(stream) if r['measure']=='cpt_sft_minus_sft']
    text+='\n相同训练种子内比较两种 SFT 的最低开发集 NLL，再对已完成配对取均值。正值表示 CPT 后 SFT 的 NLL 较高。\n\n'+table(['尺度','配对种子','配对数','平均 NLL 差','种子间样本标准差'],[(r['scale'],r['seeds'],r['n'],f"{float(r['mean']):+.5f}",f"{float(r['sample_sd']):.5f}" if r['sample_sd'] else 'NA（单种子）') for r in paired])
    ppl=[]
    for f in sorted((W/'results/ppl').glob('*/*.json')):
        row=json.loads(f.read_text())
        for source,v in row['sources'].items():
            ppl.append((f.parent.name,f.stem,source,v['n'],v['targets'],round(v['ppl'],3),row['tokenizer_sha256'][:10]))
    if ppl:text+='\n## 开发集分项困惑度\n\n'+table(['尺度','阶段','来源','条数','预测 token','PPL','分词器散列前缀'],ppl)
    extended=W/'results/ppl_full_vs_milestone.csv'
    if extended.is_file():
        from ppl_plot import main as draw_ppl
        draw_ppl()
        text+='\n![扩展训练与主线开发困惑度](../figures/extended_cpt_ppl.png)\n\n扩展分支同时改变了训练量和语料组成。通用文本困惑度不代表选择题正确率。该分支未进入冻结的生成矩阵。\n'
        with extended.open() as stream:
            differences=list(csv.DictReader(stream))
        text+='\n### 扩展 CPT 相对 500 万 token 里程碑的变化\n\n每个来源在相同开发文档上配对抽样 10,000 次，按预测 token 数加权后重算困惑度。负值表示扩展训练后的困惑度较低。\n\n'+table(
            ['尺度','来源','文档数','有效 token','里程碑 PPL','扩展 PPL','差值','95% 区间'],
            [(r['scale'],r['source'],r['n'],r['targets'],f"{float(r['cpt']):.3f}",f"{float(r['cpt_full']):.3f}",
              f"{float(r['delta']):+.3f}",f"[{float(r['ci_low']):+.3f}, {float(r['ci_high']):+.3f}]") for r in differences])
    text+='\n[训练耗时与显存](../results/training_cost.csv) · [逐类引用错误](../results/citation_errors.csv) · [开发集重排与延迟](rerank_dev_zh.md)\n'
    from report_examples import rows as example_rows
    text+='\n## 逐题对照举例\n\n按固定哈希顺序在每种实际观察到的转变中各取一题。尺度为 0.8B 基座，比较同一输入的闭卷与法规开卷回答。\n\n'+table(['匿名题号','变化','金标条数','闭卷','开卷','可见片段数'],example_rows())
    fixed=[]
    for scale,stage,_ in lock['combinations']:
        panel=W/'results/fixed_control/test'/scale/stage
        matches=[]
        for f in panel.glob('*/complete.json'):
            receipt=json.loads(f.read_text())
            predictions=f.parent/'predictions.jsonl'
            first=json.loads(predictions.open().readline())
            if first['model_hash']==lock['model_hashes'][scale+'/'+stage] and digest(predictions)==receipt['sha256']:
                matches.append(receipt)
        assert len(matches)==1, (scale,stage,'固定候选评测缺失或有多个版本')
        v=matches[0]
        fixed.append((scale,stage,v['source_count'],v['n'],v['correct'],round(v['accuracy'],4)))
    text+='\n## STARD 固定候选上限实验\n\n每题提供一个已知正确引用及两个同法近邻干扰项，模型自由生成引用。指标衡量给定三项后的选择能力。\n\n'+table(['尺度','阶段','原始题数','有合格候选题数','命中','准确率'],fixed)
    from index_coverage import main as compute_coverage
    compute_coverage()
    with (W/'results/locked_stard_index_coverage.csv').open() as stream:
        coverage=list(csv.DictReader(stream))
    text+='\n## 正式 STARD 法规库覆盖率\n\n按冻结检索协议解析每条金标，在排序之前核对索引中的法规标题与条款。案例片段另作案例证据。\n\n'+table(
        ['索引','题数','全部金标可入库','部分可入库','均不可入库','已覆盖引用 / 全部引用','逐题平均覆盖率'],
        [(r['corpus'],r['questions'],r['full'],r['partial'],r['no_target'],r['covered_targets']+' / '+r['all_targets'],f"{100*float(r['mean_coverage']):.2f}%") for r in coverage])
    with (W/'results/training_cost.csv').open() as stream:
        training_costs=list(csv.DictReader(stream))
    text+='\n## 训练耗时与显存\n\n单卡作业时长取自启动和退出记录，含加载及验证。优化器步耗时按日志累加。共享 GPU 上并发作业的计时可能重叠。\n\n'+table(
        ['尺度','阶段','配方','种子','步数','优化器步合计（小时）','单卡作业（小时）','峰值 GiB','状态'],
        [(r['scale'],r['stage'],r['recipe'] or '—',r['seed'],r['measured_updates'],f"{float(r['update_hours']):.3f}",
          f"{float(r['gpu_hours']):.3f}" if r['gpu_hours'] else 'NA（'+r['gpu_hours_missing_reason']+'）',
          f"{float(r['peak_gib']):.2f}" if r['peak_gib'] else 'NA',r['status']) for r in training_costs])
    from history_lookup import main as history_lookup
    history_lookup()
    text+='\n[历史法规查表实验附录](historical_lookup_zh.md)\n'
    from cpu_rank_report import main as cpu_rank_report
    cpu_rank_report()
    text+='\n[正式题集 CPU 独立检索对照及置信区间](locked_cpu_retrieval_zh.md)\n'
    from format_diagnostics import main as format_audit
    formats=format_audit(final=True)
    text+='\n## 输出格式与缺失原因\n\nCAIL 的有效格式要求整段回答能解析为 JSON 对象，CMMLU 要求去除首尾空白后只有一个选项字母。字段有效性及正确性另计。触及生成长度上限和输入截断按格式不合格样本计数，两项可能重叠。未对输出做补全或宽松重判。\n\n'+table(
        ['尺度','阶段','条件','任务','题数','格式不合格','其中达到输出上限','其中输入截断'],
        [(r['scale'],r['stage'],r['condition'],r['source'],r['n'],r['invalid'],r['hit_cap_invalid'],r['question_truncated_invalid']) for r in formats])
    text+='\n[输出格式诊断底表](../results/output_format.csv)\n'
    (W/'reports/final_report_zh.md').write_text(text)
    chosen=[]
    for stage,condition,base,basecond in [('cpt_sft','closed','sft','closed'),('grpo','closed','cpt_sft','closed'),('base','laws_cases','base','laws')]:
        chosen+=next(([r] for r in p if r['scale']=='test2' and r['stage']==stage and r['condition']==condition and r['baseline']==base and r['baseline_condition']==basecond and r['task']=='stard'),[])
    poster='# 海报摘要\n\n0.8B 基座的三项预指定配对结果。指标为 STARD 自由引用严格命中率。\n\n'
    for r in chosen:poster+=f"- {r['stage']} / {r['condition']} 相对 {r['baseline']} / {r['baseline_condition']}，差值 {100*float(r['delta']):+.1f} 个百分点，95% 区间 [{100*float(r['ci_low']):+.1f}, {100*float(r['ci_high']):+.1f}]，n={r['n']}。\n"
    (W/'reports/poster_summary_zh.md').write_text(poster)
    members=[W/'results/output_format.csv',W/'README.md',W/'env.sh',W/'run_all.sh',*sorted((W/'src').glob('*.py')),*sorted((W/'src').glob('*.sh')),*sorted((W/'tests').glob('*.py')),*sorted((W/'configs').glob('*.yaml')),W/'configs/legal_aliases.json',W/'configs/final_lock.json',*[W/'results'/f for f in ['metrics.csv','paired_delta.csv','cost.csv','training_seed_summary.csv','training_cost.csv','citation_errors.csv','grpo_training_summary.csv','dpo_dev_progress.csv','dpo_length_summary.csv','dev_seed_nll_summary.csv']],W/'reports/final_report_zh.md',W/'reports/poster_summary_zh.md',W/'reports/reproduce.md',W/'reports/historical_lookup_zh.md',W/'results/historical_lookup.csv',W/'results/sft_token_breakdown.csv',W/'results/locked_stard_index_coverage.csv']
    if (W/'results/retrieval_device_agreement.csv').exists():
        members.append(W/'results/retrieval_device_agreement.csv')
    members.extend([W/'reports/locked_cpu_retrieval_zh.md',W/'results/locked_rank_cpu.csv',W/'results/locked_rank_cpu_paired.csv'])
    if extended.is_file():members.extend([extended,W/'results/extended_cpt_ppl.csv',W/'figures/extended_cpt_ppl.png'])
    with tarfile.open(W/'reports/shareable.tar.gz','w:gz') as tar:
        for file in members:tar.add(file,arcname=str(file.relative_to(W)),recursive=False)
if __name__=='__main__':main()
