from tables import *
from credits import byline,role
from state import cfg
def tab(headers,body):
    return '| '+' | '.join(headers)+' |\n|'+'---|'*len(headers)+'\n'+'\n'.join('| '+' | '.join(map(str,r))+' |' for r in body)
def rounded(v):return f'{float(v):.2f}' if v!='' else '—'
def documents():
    raw=records('main');pairs=[r for r in records('paired') if r['seed']=='7' and r['metric']=='stard']
    chains=[r for r in records('chains') if r['seed']=='7' and r['route'] in ('M','C','D','E')]
    dev=[r for r in records('dev_selection') if r['seed']=='7'];n=len(raw)
    ledger=read(W/'ledger.json')
    old=records('historical_json')
    tests={s:[r for r in raw if r['scale']==s] for s in scales}
    completed=[s for s in scales if len(tests[s])==7]
    hs=sum(float(r['effective_s']) for r in records('stages') if r['seed']=='7' and r['stage'] in ('P','M','C','D','E'))/3600
    note=f"目前已核验 {n}/21 组，即 {n*486:,}/10,206 条核心预测。P0 主实验训练合计 {hs:.3f} 有效 GPU 小时。"
    note+=('完整尺度为 '+'、'.join(completed)+'。' if completed else '尚无完整尺度，不能据此推荐预算分配。')
    note+='两模型共同认定 92 条回答捏造了个案事实，分歧复查后计 102/756 条（13.49%）。'
    if n==21:note+=' 九条链偏差均低于 0.46%。没有一条替换策略在六项校正后显示明确优势。若以严格法条命中为主，可保留直接 SFT 为参考配方。0.8B 加检索值得优先考虑，27B 强制检索则显著降低基座命中。'
    intro=f'''# 一小时 GPU 时间，中文法律模型该用在哪里？

**{byline(True)}**

{note}

本研究把一个小时分成 50 分钟共同监督训练与可重新分配的 10 分钟。法规继续预训练（CPT）必须放在监督训练之前，按可验证奖励优化（GRPO）则接在监督训练之后。给定相同的总时间，哪个选择能提高严格单条法条命中率，还能保留通用能力？三个 Qwen3.5 官方后训练模型分别作答。

## 预先指定的主要比较

'''
    primary=[r for r in pairs if r['contrast'] in ['D-C','E-C']]
    if primary:
        intro+=tab(['规模','比较','正确数 / 150','百分点','95% 区间','六项校正区间'],[[r['scale'],r['contrast'],r['raw'],rounded(r['pp']),f"[{rounded(r['lo95'])}, {rounded(r['hi95'])}]",f"[{rounded(r['bonferroni_lo'])}, {rounded(r['bonferroni_hi'])}]"] for r in primary])
    else:intro+='D−C 与 E−C 待测。前者估计将末尾十分钟 SFT 换成前置 CPT 的变化，后者估计将同一段时间换为 GRPO 的变化。'
    intro+='''
    
## 证据边界

旧实验是按训练数据量安排的不同路线，不能用来确定等时胜者。V2 测试表现已被查看，因此将本轮视为后续研究。冻结的开发集决定给谁加检索，原始测试题不参与调参。下文历史诊断、实验设计和正式结果分别列示。

## 如何解释胜负

4B 直接 SFT 的严格命中由 45 增至 63。只去除空白和末尾句号后，基座与 SFT 分别命中 65、63 题。严格输出改善不足以证明法律知识提升。训练与检索的交互也随格式规则改变。区间包含零仍允许存在实际差异。'''
    method='''# 七组对照与计费

|组|路线|训练目标时间|可解释的变化|
|---|---|---|---|
|A|官方基座闭卷|0|起点|
|B|官方基座加法规检索|0|基座检索收益或干扰|
|M|直接 SFT|50 分钟|共享父检查点|
|C|M 接续 SFT|60 分钟|末段监督增益|
|D|CPT 后 SFT|10 + 50 分钟|前置适配与机会成本|
|E|M 接续 GRPO|50 + 10 分钟|同一父模型上的奖励更新|
|F|开发集胜者加法规检索|复用|训练与检索的交互|

## 如何维持公平

每尺度在一张共享 RTX 6000D 上逐作业运行。LoRA 仅作用于语言注意力 q、v 投影，秩 8、缩放参数 16、dropout 0.05。基座采用 NF4 双重量化及 BF16 计算。基础和视觉权重冻结。每次语言建模更新累积 16 条，按有效目标数加权。全阶段采用 AdamW，3% 时间预热后余弦衰减。初始学习率乘数下限 0.1。SFT 峰值 5×10⁻⁵，CPT 峰值 10⁻⁴。C 恢复 M 的权重、优化器、随机状态与游标。D 的监督阶段重置优化器，样本起点与 M 相同。

GRPO 以 M 作固定参考，使用新优化器，学习率峰值 5×10⁻⁶。四个提示各采四个回答，温度 0.8，最多 96 token。按组内总体标准差加 10⁻⁴ 归一化优势。KL 系数为 0.04，概率比裁剪到 0.8–1.2。每批只做一次同策略更新，旧概率来自当前策略的脱离梯度副本，故初始比率为 1，裁剪不产生额外更新。

## 计时与恢复

每个完整更新前后同步 CUDA，单调时钟计入采样、验证器、参考前向、策略前反向和更新。剩余时间小于最近五步中位数的 85% 时停止尝试。超时更新整步作废，保留上个检查点。偏离 3,600 秒超过 72 秒的链标记超差。三尺度共享 M 后计划有效训练 6.5 小时，独立重跑三条路线为 9 小时。这两个数都不含额外开销。'''
    data='''# 数据覆盖与监督信号

![样本和标签](figures/sft_pool.png)

同一配方对不同任务的影响不能只看样本数。案例答案包含长段裁判理由，STARD 每题只提供一个短引用。两者在有效监督中的权重相差很大。下表描述完整数据池，限时实际读取量另见 sft_exposure.csv。

'''+tab(['来源','候选','超长','保留','标签','标签占比'],[[r['source'],r['raw'],r['too_long'],r['rows'],r['targets'],rounded(r['target_pct'])+'%'] for r in records('sft_pool')])+'''

## 防泄漏与检索

训练、开发及测试按案件或问题分组，自动核查未见交集。法规训练流仅来自法规正文，取 1,754 份文档的 500 万位置。三尺度共用相同 ID 顺序，读完后从头循环。0.8B 的 74M 扩展另含 5 万条案情，不能据其结果单独识别文本规模效应。

B 和 F 只用冻结法规库，BAAI/bge-m3 按原题取前三条。核对缓存、索引与实际渲染的提示，离线检查中 486 道题均能容纳三条完整证据。通用题和资料不足题同样强制检索。立法版本、候选排序和提示长度都可能影响表现。'''
    result='''# 正式结果与推理质量

以开发集 64 题闭卷严格 Hit@1 比较 C、D、E，平分依次优先 C、D、E。思考关闭、贪心解码、上下文最多 4,096、核心输出上限 96 token。下表均为主种子 7。

'''
    if dev:result+=tab(['规模','C /64','D /64','E /64','入选'],[[r[k] for k in ['scale','C','D','E','winner']] for r in dev])+'\n\n'
    if raw:result+=tab(['规模','组','法律 /150','通用 /300','格式错 /300','拒答 /36','日期标记 /36'],[[r[k] for k in ['scale','method','stard_count','cmmlu_count','format_error_count','refusal_count','date_flag_count']] for r in raw])
    else:result+='尚无验收通过的正式组。'
    result+='''
    
严格拒答只认规范短语。日期标记是正则代理，包括可能提及日期的非捏造回答。法定期限不等于个案签收日期。下文用 Codex 和 DeepSeek 评估无依据断言，另列分歧。可回答题另计严格过度拒答。'''
    costs='''# 训练成本与推理开销

'''
    if chains:
        costs+=tab(['规模','链','有效秒','占卡秒','偏差 %','输入','目标','生成'],[[r['scale'],r['route'],rounded(r['effective_s']),rounded(r['wall_s']),rounded(r['deviation_pct']),r['inputs'],r['targets'],r['generated']] for r in chains])
    else:costs+='暂无完整正式训练链。'
    costs+='\n\n'+f"本次快照中，已结束的 V3 单卡作业合计 {ledger['gpu_wall_finished_s']/3600:.3f} 小时，包括演练。排队另计。"+'''

M 只物理训练一次，C 和 E 的独立链费用都要包含它。stage 记录区分目标 token、输入位置及在线生成 token。GRPO 对每提示四个回答评分，记录同分比例和参考前向开销。零训练基线没有每训练小时收益。P50/P95 是单题模型生成时间，不把历史检索缓存的耗时重复计费。

## 一致性与不确定性

按相同题组配对重采样 10,000 次，STARD 按金标数 1、2、≥3 分层，CMMLU 按科目分层，负控按模板分层。报告百分点差的百分位 95% 区间。六个主比较另列 Bonferroni 同时区间。尺度间差值之差共享抽样索引，训练种子间差异单列。

闭卷相对 A 的 CMMLU 差值同时受知识与作答格式影响。B、F 的变化反映检索干扰。以 W 表示开发胜者，比较 (F−W)−(B−A) 估计检索增益随训练的改变。正值表示增益扩大。W 的选择不确定性未被题目重采样覆盖。

法规、裁判理由与通用文本各取 48 份开发样本，以目标数加权平均负对数似然后取指数。只按同文本和分词口径解释。'''
    fail='''# 从失败案例区分知识与输出格式

![JSON 诊断](figures/historical_json.png)

此前的 4B 固定数据量实验中，直接 SFT 的 300 份闭卷输出均为有效 JSON。CPT 后接 SFT 仅 166 份有效。另 134 份在完整对象后继续输出且全部达到 256 token 上限，82 份逐字重复完整对象。严格判分的法条 micro-F1 从 66.76% 降至 45.64%。只解析首对象时后者变成 66.57%，这只能定位失败机制。两阶段的原始严格评分始终保留。

在有期徒刑月数可评分的 284 题中，直接 SFT 覆盖 284 题，平均绝对误差 15.35 个月。CPT 后 SFT 仅覆盖 155 题，误差 19.87 个月。不能把不同覆盖下的误差直接解释为刑期预测能力差距。

## 补充对照

在开发集验证单对象 JSON 约束，保持 4B C、D 的解码条件匹配。附加种子固定为 17、42。扩展用 0.8B 历史 5M 与 74M 末步分别接续相同时长 SFT，再对照 4B 中 STARD 权重提高八倍的版本。各阶段当前状态见验收文件。

## 限制与责任

**个人贡献**　{ROLE}

**生成式 AI 使用**　OpenAI Codex（GPT-6）协助编程、数据处理、训练监测、评分、分析与写作，并与 DeepSeek Flash 分别评审匿名回答。Codex 复查分歧并重读 30 份问答。未进行人工标注。报告只描述研究样本，不能作为法律建议。受限数据、权重、预测与盲审文本不公开。'''
    fail=fail.replace('{ROLE}',role(True))
    pages=[intro,method,data,result]
    if n==21:
        from findings import extra_pages,extensions
        pages+=extra_pages()
    pages+=[costs,fail]
    if n==21:pages+=extensions()
    save(R/'report_zh.md','\n\n---\n\n'.join(pages))
    return n,completed,primary,raw,pairs
if __name__=='__main__':documents()
