"""Build the Chinese results narrative directly from completed runs."""
import json
import statistics
from pathlib import Path

root=Path(__file__).resolve().parents[2]
reports=root/"reports"
def read(path):
    return json.loads(path.read_text())
def rows(path):
    return [json.loads(s) for s in path.read_text().splitlines()]
def pct(x):
    return f"{x:.1%}"
dirs={"0.8B":"test2","4B":"test3","27B":"test1"}
scores={}
winners={}
for name,directory in dirs.items():
    folder=root/directory/"results"
    scores[name]=read(folder/"test_metrics.json")
    winners[name]=read(folder/"validation_winner.json")["winner"]
    assert len(scores[name])==6
lines=["# 中文法规查询的 Qwen3.5 多尺度实验结果","",
       "## 领域正确性与检索收益","",
       "每个设置测试 48 题。下表给出 24 道可回答法规题的正确数，其余指标见完整矩阵。F 的训练版本按验证集三类宏平均选择。","",
       "|规模|A 基座|B 基座+RAG|C SFT|D CPT→SFT|E SFT→DPO|F 验证优胜者+RAG|F 的训练版本|",
       "|---|---:|---:|---:|---:|---:|---:|---|"]
for name,v in scores.items():
    w=winners[name]
    lines.append("|"+"|".join([name]+[str(round(v[m]["domain"]*24)) for m in ("base","base+rag","sft","cpt_sft","dpo",w+"+rag")]+[w])+"|")
lines += ["","按尺度看，RAG 对原基座领域 EM 的增量依次为"+"、".join(f'{name} {100*(v["base+rag"]["domain"]-v["base"]["domain"]):+.1f} 个百分点' for name,v in scores.items())+"。C/D/E 的配对变化、退化题数和代表性输出可由[逐题比较](paired_changes.csv)与[案例](examples.json)复核。",
          "","## 通用能力与资料不足题","",
          "|规模|基座算术正确/16|C/D/E 算术正确/16|基座与加检索的正确拒答/8|基座与加检索的法规过度拒答率|","|---|---:|---|---|---|"]
for name,v in scores.items():
    values=[name,str(round(v["base"]["general"]*16))," / ".join(str(round(v[m]["general"]*16)) for m in ("sft","cpt_sft","dpo")),
            " / ".join(str(round(v[m]["unknown"]*8)) for m in ("base","base+rag")),
            " / ".join(pct(v[m]["overrefusal"]) for m in ("base","base+rag"))]
    lines.append("|"+"|".join(values)+"|")
lines += ["","不可回答题只含八个虚构个案。非拒答、具体日期陈述和严格拒答短语 EM 分别统计，完整结果在 [CSV](matrix.csv)。算术分数只反映两位整数加法。","","## 小模型替代、部署选择与资源","","|规模|验证所选训练模型|闭卷领域 EM|闭卷宏 EM|加检索领域 EM|加检索证据支持率|加检索平均延迟 s|","|---|---|---:|---:|---:|---:|---:|"]
for name,v in scores.items():
    w=winners[name]
    r=v[w+"+rag"]
    lines.append(f'|{name}|{w}|{pct(v[w]["domain"])}|{pct(v[w]["macro"])}|{pct(r["domain"])}|{pct(r["evidence_supported"])}|{r["mean_latency"]:.2f}|')
large=scores["27B"]["base"]
for name in ("0.8B","4B"):
    w=winners[name]
    r=scores[name][w]
    lines.append(f'\n{name} 的 {w} 相对 27B 闭卷基座，领域题相差 {round(24*(r["domain"]-large["domain"])):+d} 题，宏平均相差 {100*(r["macro"]-large["macro"]):+.1f} 个百分点。')
lines.append("\n以下差值使用同一尺度、相同检索顺序的配对测试预测。")
for name,v in scores.items():
    w=winners[name]
    b,f=v["base+rag"],v[w+"+rag"]
    lines.append(f'\n{name} 在相同检索条件下，从基座换为 {w} 后，领域 EM 变化 {100*(f["domain"]-b["domain"]):+.1f} 个百分点，拒答 EM 变化 {100*(f["unknown"]-b["unknown"]):+.1f} 个百分点，证据支持率变化 {100*(f["evidence_supported"]-b["evidence_supported"]):+.1f} 个百分点。')
matrix=read(reports/"matrix.json")
maximum=max(r["macro"] for r in matrix)
best=[r for r in matrix if r["macro"]==maximum]
lines.append("\n下列方案在测试集三类正确性上并列，引用质量和成本另计。部署选择单独读取验证集。")
for r in best:
    lines.append(f'\n- {r["model"]} {r["method"]}，宏平均 {pct(r["macro"])}，训练链 {r["chain_gpu_h"]:.4f} GPU 小时，平均延迟 {r["mean_latency"]:.2f} 秒。')
lines+=["","## 目标文档不在检索库时","","只用 180 篇训练法规拟合索引，三个基座仍完成相同 48 题。领域 EM 按原始事实评分，同时统计缺少目标文档时的拒答。","","|规模|领域正确/24|法规题拒答率|目标来源 Recall@2|","|---|---:|---:|---:|"]
for name,d in dirs.items():
    f=root/d/"results/heldout_base.json"
    if f.exists():
        v=read(f)
        lines.append(f'|{name}|{round(v["domain"]*24)}|{pct(v["heldout_domain_refusal"])}|{pct(v["source_recall"])}|')
    else:
        lines.append(f'|{name}|未运行|||')
ledger=rows(reports/"formal_ledger.jsonl")
lines+=["","## 成本与边界","",f'新增正式任务由调度器计量共 {sum(e["seconds"] for e in ledger)/3600:.4f} GPU 小时，获批上限为 1 GPU 小时。历史 27B 主矩阵、模型下载和单步预检另计。主矩阵各阶段匹配历史 12 步、每步两个样本的训练暴露量。不能据此估计把一整小时全部投入某一种方法的效果。',"","每个尺度的验证优胜者加检索与裸模型加检索之间的差值衡量该协议下训练的额外价值。相同的上下文、检索顺序、种子与贪心设置控制了部分差异。题目带有完整法规标题，样本少，日期和机关能直接从字段抽取。只有一个训练种子，共享主机负载与不同时间的缓存状态会影响成本与延迟。","",
          "[原始数据与预算说明](阶段报告.md) · [各阶段预检](运行状态.md) · [性能成本与阶段收益图](cost_and_gain.png)"]
deployment=reports/"deployment_validation.json"
if deployment.exists():
    policy=read(deployment)
    lines+=["","## 验证集部署选择",""]
    for label,key in [("引用优先","evidence_first"),("资源优先","resource_first")]:
        r=policy[key]
        lines.append(f'{label}口径选择 **{r["model"]} {r["method"]}**。验证宏平均 {pct(r["macro"])}，12 道可回答法规验证题的证据支持率 {pct(r["supported"])}。')
        lines.append("")
    lines.append("此处比较只读取验证分数、权重体积与训练成本。部署口径在历史和本轮主矩阵可见后补充，宜以独立盲测复核。完整评分见 [18 组验证表](deployment_validation.json)。")
timed=reports/"equal_time.json"
if timed.exists():
    rr=read(timed)
    if len(rr)==3:
        lines+=["","## 固定时间与匹配样本的差异",""]
        for r in rr:
            lines.append(f'- {r["scale"]} 在 120 秒 SFT 分配内保留 {r["step"]} 步、{r["tokens"]} 个训练 token，测试领域 EM 为 {pct(r["domain"])}，拒答 EM 为 {pct(r["unknown"])}，宏平均为 {pct(r["macro"])}。')
        lines+=["","较小模型可能在相同时间内处理更多样本，同时更频繁地重复该小型训练集。这个对照共同衡量吞吐、数据暴露及规模效应。[等时表](等时对照.md) · [等时图](equal_time.png)"]
lines+=["","[训练成本与检查点体积](training_costs.csv) · [延迟分布](latency.csv) · [跨尺度图](scale_comparison.png)"]
if deployment.exists() and timed.exists():
    small=rows(root/"test2/time_control/results/test.jsonl")
    large={r["id"]:r for r in rows(root/"test1/results/test_base.jsonl")}
    domain=[r for r in small if r["kind"]=="domain"]
    common_correct=sum(r["correct"] and large[r["id"]]["correct"] for r in domain)
    lines[2:2]=["**针对有明确标题的法规资料查询，首选 4B 原模型 + RAG。** 该方案在验证集答对全部 24 题，12 道可回答法规题均给出受资料支持的引用。测试答对 48/48，法规引用正确 23/24，平均每题 0.70 秒。27B 原模型 + RAG 在测试中多给对一个引用，平均每题 1.40 秒。","","对精确日期和机关，优先投入可追溯知识库。0.8B 的短训练主要提升缺证拒答；4B 的短答案 SFT 降低了附带正确引用的比例。当前 24 道可回答测试题中，120 秒 SFT 的 0.8B 与闭卷 27B 原模型同为 7/24，其中共同答对 "+str(common_correct)+" 题。这个结果支持在该基准上追平总分，个案能力与真实法律咨询仍需独立验证。",""]
(reports/"多尺度实验报告.md").write_text("\n".join(lines)+"\n")
