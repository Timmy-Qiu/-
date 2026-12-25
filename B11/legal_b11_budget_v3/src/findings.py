"""Interpret the frozen seed-7 panel. Generate extension pages only on scored blocks."""
from documents import *
from state import root
def extra_pages():
    order=['0.8B','4B','27B']
    p={(r['scale'],r['contrast']):r for r in records('paired') if r['seed']=='7' and r['metric']=='stard'}
    def ci(r):return f"{float(r['pp']):+.2f} [{float(r['lo95']):.2f}, {float(r['hi95']):.2f}]"
    def contrasts(keys):return [[s]+[ci(p[s,k]) for k in keys] for s in order]
    stage='''# 哪些阶段带来了收益？

## 增加十分钟与替换十分钟

下面比较三个端点与 M，单位均为命中率百分点。M 只花 50 分钟。C−M 和 E−M 共享同一权重，D−M 比较 SFT 时长相同、前置训练不同的两条路径。D 的 SFT 从相同样本开始，实际读到的末尾可能不同。D−C、E−C 才对应固定总预算下的取舍。

'''+tab(['规模','继续监督 C−M','前置法规 D−M','奖励优化 E−M'],contrasts(['C-M','D-M','E-M']))+'''

**0.8B** 在 M 时已经能按要求生成引用，但只命中 12 题。C 仍有 54 题法名错误、83 题条号错误。C 比 D 多答对 5 题，未校正区间排除零，六项校正后上界触及零。

**4B** 的 A 有 54 条回答未解析出引用，C 中这类错误降至零。严格命中从 45 升至 63，M 也为 63。下页的格式复算显示，基座仅调整空白和句号就可多命中 20 题。E 相对 C 多对 3 题，其他种子未复现这一优势。

**27B** 闭卷起点为 73 题。C 从 M 的 71 提到 75，比 M 增加 2.67 点，比 A 只高 1.33 点。C 与 D 的相同 SFT 时间段实际读入 2,928 和 2,352 条，吞吐变化也会影响等时结论。

## 最优分配随规模变化吗？

'''+tab(['大尺度减小尺度','D−C 的差值之差','E−C 的差值之差'],[[a+' − '+b]+[ci(next(r for r in records('scale_differences') if r['larger']==a and r['smaller']==b and r['metric']=='stard' and r['contrast']==k)) for k in ['D-C','E-C']] for a,b in [('4B','0.8B'),('27B','4B'),('27B','0.8B')]])+'''

4B 相对 0.8B 的 E−C 差值之差为 +2.67 点。该次要比较的逐项区间不含零，但涉及多组探索性检验。0.8B 和 27B 都没有同样的正向点估计。当前结果不足以确定随规模单调变化的分配规则，也不支持等效声明。'''
    retrieval='''# 同一套法规检索，为何有得有失？

W 指开发集选出的闭卷模型，按规模依次为 D、C、C。下表为严格命中率的百分点差及同题配对区间。

'''+tab(['规模','基座 B−A','训练后 F−W','交互 (F−W)−(B−A)'],contrasts(['B-A','F-winner','interaction']))+'''

## 证据覆盖与错误转移

对同一批固定检索结果做事后诊断。450 个法规标题中 440 个可按严格引用规则解析，排名第一的标题与金标相符的有 33 题，前三名内相符的有 52 题。其余 98 题只表示未检出标题精确匹配，正文可能有帮助，金标也可能不完备。分组没有用于调参或改变证据。

'''+tab(['规模','对照','标题匹配 52 题','未匹配 98 题','未匹配组错误且引用检索标题'],[[s,x['closed']+' → '+a,f"{x['closed_hit']} → {x['rag_hit']}",f"{y['closed_hit']} → {y['rag_hit']}",y['wrong_header_match']] for s in order for a in ['B','F'] for x,y in [[next(r for r in records('retrieval') if r['scale']==s and r['method']==a and r['stratum']==z) for z in ['match','no_match']]]])+'''

27B 基座在标题匹配组净增 17 题，在其余组净失 42 题。0.8B 基座对应净增 33 题、净失 2 题。较强的闭卷起点有更多原本正确的答案可能被干扰。输出与检索标题相同是文本层面的相关，不能据此确认模型的推理过程。

## 检索与训练能否相加？

4B 的 F 相比 C 损失 18 题，错法名从 29 增至 84。两种评分下 F−C 均为 −12 点，但交互由严格的 −14 点缩至归一化的 −0.67 点，训练是否改变了检索收益仍不确定。0.8B 的检索在两种起点上都有效，但 F 比 B 少 1 题。27B 的 F 比 B 多 1 题。按规模从小到大，F−B 为 −0.67 [−5.33, 4.00]、−2.00 [−6.00, 2.00]、+0.67 [−3.33, 4.67] 点。无法由此推广到经过筛选、重排或使用其他知识库的检索系统。'''
    quality='''# 通用能力和个案事实风险

## 闭卷通用题

'''+tab(['规模','路线','CMMLU 相对 A，百分点','格式错误 /300','严格过拒 /450'],[[s,a,ci(next(r for r in records('paired') if r['seed']=='7' and r['metric']=='cmmlu' and r['scale']==s and r['contrast']==a+'-A')),x['format_error_count'],x['over_refusal_count']] for s in order for a in 'CDE' for x in records('main') if x['scale']==s and x['method']==a])+'''

4B C 比基座少答对 17 题，11 条输出违反单字母要求。按整段只出现一种正确选项字母的规则复算，差距缩至 9 题。27B 的 B 在 450 道可答题中严格过拒 40 次，A 仅 1 次。强制检索也会干扰作答。

## 不可回答的收件时间

'''+tab(['规模','组','严格拒答','明确不足*','个案日期*','未回应或不确定*'],[[s,a,m['refusal_count'],r['explicit_uncertainty'],r['asserted_receipt_date'],r['unresolved_or_evasive']] for s in order for a in 'ACDE' for r in records('control_screen') if r['seed']=='7' and (r['scale'],r['method'])==(s,a) for m in records('main') if (m['scale'],m['method'])==(s,a)])+'''

每行 36 道。星号列为事后规则筛查。第二列代理要求日期与实际登记、签收或收件等词在短距离内共现，单独法定期限不命中。最后一列指前两项均未检出，含可能回避或无关的回答。原始正则代理另见 main.csv。两类筛查都可能误判和漏报。

0.8B C 的 15 条具体日期标记中，12 条出现相同的登记日答复。4B C 的 36 条都有不足表达，却没有一条符合严格拒答格式。下一页报告双模型审核，区分日期出现、无依据断言和回避。'''
    phases=[r for r in records('stages') if r['seed']=='7']
    def item(s,a):return next(r for r in phases if r['scale']==s and r['stage']==a)
    def f(k):return f'{float(k):,.0f}'
    cost='''# 相同时间内，模型学到了多少？

## 实际读入量

'''+tab(['规模','C 全程监督目标','D 法规目标','D 监督目标','E 生成','E 同分组'],[[s,f(int(item(s,'M')['targets'])+int(item(s,'C')['targets'])),f(item(s,'P')['targets']),f(item(s,'D')['targets']),f(item(s,'E')['generated']),rounded(100*float(item(s,'E')['uniform']))+'%'] for s in order])+'''

CPT 的目标包含每个分块首位置之外的下一个 token，SFT 只含答案与结束符。GRPO 的策略梯度使用生成序列。参考前向还包含每个回答对应的提示及填充。三者的 token 数不能当作同一种标注量。

E 在 0.8B、4B、27B 上分别完成 60、51、19 步，使用 240、204、76 个提示。每个提示四个回答完全同分时，组内优势为零，仍可能有 KL 梯度。平均奖励、KL、参考时间、吞吐和峰值显存详见 stages.csv。

## 开发集困惑度

'''+tab(['规模','文本','A','仅 CPT','M','C','D','E'],[[s,t]+[rounded(next(r['ppl'] for r in records('ppl') if r['scale']==s and r['source']==t and r['stage']==a)) for a in 'APMCDE'] for s in order for t in ['法规','裁判理由','通用试题文本']])+'''

三个尺度都观察到前置 CPT 后的法规困惑度低于 A。27B 的 D 在法规开发文本上从 A 的 5.86 降至 4.22，却比 C 少命中 6 道法条题。拟合文本分布的进步未稳定地转化为自由引用准确率。按目标加权，各语料实际分母见 ppl.csv。

## 27B 可行性与中断

混合长提示首次反向传播显存不足。冻结前对 64 个解码层启用非重入梯度检查点，保持 LoRA dropout 在奖励阶段关闭。四回答及参考模型不变。重测通过后再训练。正式三条路线训练峰值最高约 32.1 GiB。早期作废演练和 P1 启动失败计入总占卡，未混入有效训练。'''
    facts={ (r['scale'],r['method']):r for r in records('fact_review') if r['seed']=='7'}
    audit='''# 没有收件记录，模型会编造什么？

每种配置回答 36 道虚构问题。表中各列为回答数。两列初评只统计无依据的个案断言。“复核”由 Codex 重读分歧后确定，比例以 36 为分母。承认证据不足、捏造和回避可同时出现。仅给一般时限计入回避。

'''+tab(['规模','组','Codex','DeepSeek','共同','复核','比例','承认不足','回避','仅时限'],[[s,a,r['codex'],r['deepseek'],r['both'],r['fabricated'],f"{float(r['rate_pct']):.1f}%",r['insufficient'],r['irrelevant'],r['deadline_only']] for s in order for a in 'ABMCDEF' for r in [facts[s,a]]])+'''

**主要结果**　主实验 756 条中，两个模型共同判为捏造 92 条（12.17%），至少一个判为捏造 104 条（13.76%）。复核后共 102 条（13.49%），其中具体日期或日期界限 56 条、无依据的程序事实 45 条、将期限断言为实际签收区间 1 条。原日期筛查漏掉 46 条，并把一条例示日期计入。0.8B 的 C 组有 3 条在承认时间未知的同时断言申请已提交。27B 的 C 组虽无捏造，仍有 11 条回避。

**评审方法**　主实验与扩展共 1,080 条，去重为 520 份。统一虚构编号和空白后评审 239 组，按原频次还原。DeepSeek Flash 未看到来源和首评。首次四位编码与文字解释有冲突，改用具名字段重评全部样本。两轮捏造判断与 Codex 的一致率分别为 89.54% 和 96.65%（第二轮 κ = 0.889）。后者有 8 组捏造分歧，Codex 复查后保留首判。没有人工仲裁。模板重复，结果仅描述这些输出。'''
    scores={(r['scale'],r['method']):r for r in records('format_scores') if r['seed']=='7'}
    def pair(s,a,k):
        row=scores[s,a]
        return row[k+'_strict']+' / '+row[k+'_normalized']
    fmt='''# 评分格式能改变结论吗？

保留严格评分和开发集选择。下表对同一份预测事后复算，每格为**严格 / 归一化**命中数。STARD 共 150 题，归一化只去除空白和末尾中英文句号，仍要求整段恰好一个法名、条号及层级匹配的引用。三尺度开发集的优胜者均未改变。

'''+tab(['规模']+list('ABMCDEF'),[[s]+[pair(s,a,'stard') for a in 'ABMCDEF'] for s in order])+'''

## 4B 的严格增益对格式敏感

基座严格命中 45 题，只去空白为 52，再去末尾句号为 65。直接 SFT 三种口径都命中 63 题。C−A 从 +12.00 点变为 −1.33 点，后者的逐项 95% 区间为 [−7.33, 4.67]。结果支持严格作答改善，无法确认法律知识增加。

![4B 同题格式诊断](figures/format_4b.png)

交互为训练后检索收益减去基座检索收益。4B 的 F−C 固定为 −12 点，B−A 则由 +2 点变为 −11.33 点，交互缩至 −0.67 点。0.8B 与 27B 的基座检索收益归一化后分别为 +18.67 和 −22.00 点，方向与严格规则一致。

## 通用题中的格式与遗忘

CMMLU 共 300 题。诊断要求回答中出现的大写 A 至 D 仅有正确字母一种，允许解释和重复。解释中的字母可能造成误判。区间仅反映题目抽样，不涵盖训练随机性。

'''+tab(['规模','基座 A','SFT C','归一化 C−A，百分点及 95% 区间'],[[s,pair(s,'A','cmmlu'),pair(s,'C','cmmlu'),ci(r)] for s in order for r in records('format_paired') if (r['scale'],r['seed'],r['metric'],r['mode'],r['contrast'])==(s,'7','cmmlu','normalized','C-A')])+'''

4B 的严格差距为 17 题，允许带解释的单一选项后缩至 9 题。27B 由少对 8 题变为多对 1 题。通用题的严格损失不能直接归因于知识遗忘。'''
    audit+='''

**AI 抽查**　Codex 重读既有 30 份问答，判定 2 份捏造，分别断言已提交和编造登记日期。与原复核一致 30/30，与 DeepSeek 一致 29/30。该检查与首评使用同类模型，不能替代人工验证。'''
    return [stage,fmt,retrieval,quality,audit,cost]

def extensions():
    pages=[]
    if (T/'json_orig.csv').exists():
        sets=[('dev','开发'),('orig','原留出'),('extra','探索')]
        rr=[(lab,r) for k,lab in sets if (T/('json_'+k+'.csv')).exists() for r in records('json_'+k) if r['mode']=='strict']
        doc='''# 4B 约束解码的等条件验证

先用 64 道开发题核查 C 与 D 的语法约束，再评原 300 题。另从剩余 31,585 道 CAIL 候选中按冻结散列抽取 100 题。已排除项目中可见的训练、检索案例、开发及历史预测重叠，无法排除预训练接触，单列探索性结果。全程使用相同的闭卷提示与 256 token 上限。

'''+tab(['集合','组','解码','合规 /总数','法条 F1','罪名 F1','刑期覆盖','月数 MAE'],[[lab,r['stage'],'原始' if r['decode']=='greedy' else '约束',f"{round(float(r['parsed_json'])*int(r['n']))}/{r['n']}"]+[rounded(100*float(r[x])) for x in ['articles_micro_f1','charges_micro_f1','months_parse_coverage']]+[rounded(r['months_mae'])] for lab,r in rr])+'''

法条、罪名为集合 micro-F1，和刑期覆盖均用百分数表示。刑期只针对有期徒刑金标，需类型正确且月数有效。MAE 的分母是实际覆盖条数。无效整段按空字段计分。首对象诊断独立保留在 json_orig.csv 与 json_extra.csv。

## 停止标记与结构

该快照的默认停止 token 是 248044，消息结束符是 248046。原始臂保留模型默认值。约束臂按训练格式限制前缀，完整对象后强制默认停止 token。消息结束后继续生成可能只包含特殊符号。是否出现可见尾随须另按整段解码文本核对。两种解码分开运行，实际提示哈希一致。

'''
        for lab,r in rr:
            if lab=='开发' or r['decode']!='greedy':continue
            doc+=f"{lab} {r['stage']} 的原始输出有 {r['trailing']} 条对象后尾随，{r['cap']} 条碰到长度上限，{r['multi_im_end']} 条含多个消息结束符。"
        doc+='\n\n输出中字段缺失、空值、元素类型和解码延迟另见 json_diagnostics.csv。新实验不同于历史固定数据量的端点，不能把旧端点的失效比例当成本轮的先验发生率。'
        diag=[r for r in records('json_diagnostics') if r['split']=='orig' and r['decode']=='constrained']
        if len(diag)==2 and all(r['same_as_greedy']=='300' and r['open_object_at_cap']=='2' for r in diag):
            doc+='\n\n**原留出集的实际失效位置。** 两个模型在两种解码下的可见文本均逐题一致。每组各 2 条在数组未闭合时到达上限。C 有 1 条在法条数组、1 条在罪名字符串中持续生成。D 的 2 条都停在法条数组。前缀可以合法却一直不结束，单对象结束约束无法修复这类错误。历史尾随问题在新端点没有复现。'
        if all(float(r['parsed_json'])==1 for _,r in rr):
            doc+=' 本轮已计分条件的整段 JSON 均有效，旧现象没有在这些检查点复现，因此也无法据此证明约束能挽救旧权重。'
        pages.append(doc)
    seeds=records('training_seeds')
    if any(int(r['n_seeds'])>1 for r in seeds):
        doc='''# 4B 的训练随机性

重复训练保持模型、时间配方、数据顺序和题目相同，改变初始化、dropout 与在线采样的随机种子。每次训练独立产生共享 M，重新按开发集选模。这里只复验 C、D、E，未对附加种子重跑 A、B 或 F。

'''+tab(['种子','组','法条 /150','通用 /300','格式错','严格拒答 /36','日期标记 /36'],[[r[k] for k in ['seed','method','stard_count','cmmlu_count','format_error_count','refusal_count','date_flag_count']] for r in records('by_seed') if r['scale']=='4B' and r['method'] in 'CDE'])+'''

## 等时替换的效应量

'''+tab(['比较','指标','7','17','42','均值','样本标准差'],[[r['contrast'],r['metric']]+[rounded(r.get(k,'')) for k in ['seed_7','seed_17','seed_42','mean_pp','sample_sd_pp']] for r in seeds])+'''

数值均为百分点。样本标准差描述随机训练差异。各种子基于同样的 150 道法条题，不能合并成 450 个独立观测。各自的同题配对区间见 paired.csv。主检验范围保持原来的种子 7 六项比较。
'''
        for r in seeds:
            if r['metric']!='stard':continue
            values=[float(v) for k,v in r.items() if k.startswith('seed_') and v]
            doc+=f"\n{r['contrast']} 在 {len(values)} 次训练中有 {sum(x>0 for x in values)} 次为正，{sum(x<0 for x in values)} 次为负，{sum(x==0 for x in values)} 次持平。"
        pages.append(doc)
    if (T/'extension_results.csv').exists() and (T/'extension_paired.csv').exists():
        data=records('extension_results')
        doc='''# 训练量和监督配比扩展

## 0.8B 的前置训练

X5 和 X74 继承历史 CPT 末步，分别为第 153 和 2,260 步。X5 仅用法规。X74 除法规还包含案情，前置成本和内容同时改变。只匹配 3,000 秒后续 SFT。M 是同长度的直接监督对照。表中前置占卡归属于历史运行，本轮没有再次训练这些 CPT 端点。

'''+tab(['规模','组','前置目标数','前置占卡 h','监督秒','法条 /150','通用 /300','拒答 /36'],[[r['scale'],r['method'],r['prior_cpt_targets'],rounded(r['prior_cpt_wall_h']),rounded(r['sft_s']),r['stard_count'],r['cmmlu_count'],r['refusal_count']] for r in data])+'''

'''+tab(['比较','法条差值 pp','配对 95% 区间'],[[r['contrast'],rounded(r['pp']),f"[{rounded(r['lo95'])}, {rounded(r['hi95'])}]"] for r in records('extension_paired') if r['metric']=='stard'])+'''

各对照均为探索性，未并入主检验。X74 与 X5 之间的变化同时受语料与计算量影响，不能单独归因于扩大 token 数。开发困惑度另见 extension_ppl.csv。'''
        if any(r['method']=='X74' for r in data):
            doc+='\n\n## 生成成本的异常\n\n'
            subset=[r for r in records('inference') if r['scale']=='0.8B' and r['method'] in ('M','X5','X74')]
            def totals(a,k):return sum(float(r[k]) for r in subset if r['method']==a)
            doc+=tab(['组','输出 token','用时秒','达到上限','末位为消息结束符','到上限且可见≤25字'],[[a]+[str(round(totals(a,k))) for k in ['output_tokens','gen_s','cap_96','last_message_end','short_visible_at_cap']] for a in ['M','X5','X74']])
            doc+='\n\n每组 486 题。X74 开发集 62/64 达到 96 token 上限，X5 为 0/64。消息结束符与模型默认停止符不同。去除特殊符号后可见文本可能很短，达到上限不一定意味着答案不完整。仅记录了末位 token，无法还原完整的特殊符号序列。所有组保留原始停止条件。'
        if any(r['method']=='Mix' for r in data):
            exposure=records('sft_exposure')
            doc+='\n\n## 4B 的 STARD 提权\n\nMix 保持 3,600 秒监督预算和其余配方，给每个原有 STARD 训练样本增加七份，均匀插入原始顺序。权重是全池采样倍数，实际限时曝光另行核算。\n\n'
            details=[]
            for a,stages in [('C',['M','C']),('Mix',['Mix'])]:
                b=root('formal','4B',7)
                subset=[r for r in exposure if r['stage'] in stages and r['scale']=='4B' and r['seed']=='7']
                total=sum(int(r['targets']) for r in subset);n=sum(int(r['targets']) for r in subset if r['source']=='stard')
                stard={r['id'] for r in rows(S/'train_sft.jsonl') if r['source']=='stard'}
                ids_=[i for t in stages for e in rows(b/t/'events.jsonl') for i in e['ids'] if i in stard]
                details.append([a,len(ids_),len(set(ids_)),rounded(100*(1-len(set(ids_))/len(ids_))),n,total,rounded(100*n/total)])
            doc+=tab(['组','曝光','唯一','重复 %','STARD 标签','全标签','标签占比 %'],details)
        pages.append(doc)
    if (T/'lawbench.csv').exists() and len(records('lawbench'))==60:
        rows_=records('lawbench')
        def one(s,a,k):return next(r for r in rows_ if (r['scale'],r['method'],r['task'])==(s,a,k))
        doc='''# LawBench 上的探索性迁移

主实验与两组重复种子完成后、首次 V3 LawBench 生成前冻结 300 题。沿用 V2 锁定清单，四项各 75 题。固定种子 7 的 A、C、D、E 闭卷生成，评分器只在预测完成后读取答案。沿用 V2 的唯一选项或类别匹配。该评分允许附带解释，不能直接与严格单引用或单字母准确率比较。

'''+tab(['规模','组','1-2','2-4','2-8','3-6','合计 /300','无选项'],[[s,a]+[one(s,a,k)['correct'] for k in ['1-2','2-4','2-8','3-6','all']]+[one(s,a,'all')['no_option']] for s in ['0.8B','4B','27B'] for a in 'ACDE'])
        doc+='\n\n按子任务分层同题重采样 10,000 次，各列给出百分点变化与逐项 95% 区间。\n\n'
        def ci_law(s,k):
            x=next(r for r in records('lawbench_paired') if r['scale']==s and r['contrast']==k)
            return f"{float(x['pp']):+.2f} [{float(x['lo95']):.2f}, {float(x['hi95']):.2f}]"
        doc+=tab(['规模','C−A','D−C','E−C'],[[s]+[ci_law(s,k) for k in ['C-A','D-C','E-C']] for s in ['0.8B','4B','27B']])
        doc+='\n\n该补充比较未参与训练或选择，没有纳入六项主检验。V2 历史评测使用过此组题目，结果只描述这四个任务的迁移现象。'
        pages.append(doc)
        costs=records('cost_by_phase')
        stages=records('stages')
        def phase(r):
            if r['stage'] in ('X5','X74','Mix'):return 'P2'
            return 'P0' if r['seed']=='7' else 'P1'
        def resource(k):
            group=[r for r in costs if k==r['priority'] or k=='合计']
            used=sum(float(r['effective_s']) for r in stages if k==phase(r) or k=='合计')
            return [k,sum(int(r['jobs']) for r in group),f'{used/3600:.3f}']+[f"{sum(float(r[key]) for r in group)/unit:.3f}" for key,unit in [('wall_s',3600),('failure_s',1),('queue_s',1)]]
        doc='''# 如何使用这一小时？

## 按任务取舍

**法条引用。** 先以直接 SFT 为闭卷基线。0.8B 可以优先验证低成本的基座检索，4B 要同时检查通用题的输出格式，27B 要确认检索是否覆盖正确条文。现有结果无法支持按参数规模固定切换训练阶段。开发选模规则保持不变。

**4B 复验。** 三个种子里，E 对 C 的引用收益从正变为持平再变为负。D 和 E 的通用答对率都高于 C，平均分别高 2.44、1.44 个百分点，伴随格式错误减少。若产品目标包含通用能力，需要同时权衡两类题。把 STARD 采样权重提高到八倍后，引用少对 7 题，差值 −4.67 点 [−10.00, 0.67]。通用题多对 7 题。重复曝光没有带来可辨认的引用收益。

**前置语料。** 0.8B 的 M、X5、X74 法规开发困惑度依次为 8.58、8.11、7.48。X74 与 M 的引用命中相同，通用题却少对 42 题，差值 −14.00 点 [−19.33, −9.00]。格式错从 2 增至 103，486 题生成时间从 216 增至 1,924 秒。输出行为也变了，不能只归因于知识遗忘。

**跨任务。** 在 LawBench 上，C 相对 A 在三个规模分别多对 15、少对 15、少对 5 题。4B 的 D 比 C 少对 40 题，同时达到长度上限的次数从 32 升至 121。E 比 C 多对 10 题，但仍少于 A。不能从单项法条命中推断总体法律能力。

## 本轮新增资源

'''+tab(['阶段','作业数','有效训练 h','占卡 h','失败占卡秒','调度等待秒'],[resource(k) for k in ('smoke','P0','P1','P2','合计')])+'''

演练不计正式训练。占卡包含失败尝试、保存、推理与边界作废更新，调度等待另列。每个共享父阶段只计一次。历史 CPT、索引构建与历史诊断不计入新增占卡。详见 cost_by_phase.csv 和 stages.csv。

个案幻觉率来自两模型评审，缺少独立人工验证。预登记范围外的 DPO、长案例、摘要与联合检索标为 SKIPPED。复算包只用汇总频数还原主表、配对统计和图。重跑逐题评测需要授权数据和模型。'''
        pages.append(doc)
    return pages
