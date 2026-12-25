from tables import *
from state import *
import importlib.metadata as im,platform
def main():
    names=['torch','transformers','peft','bitsandbytes','flash-linear-attention','fla-core','triton','safetensors','numpy','scipy','matplotlib','tokenizers','regex','markdown-it-py','accelerate','huggingface-hub','pyarrow']
    packages={}
    for n in names:
        try:packages[n]=im.version(n)
        except im.PackageNotFoundError:pass
    for d in im.distributions(path=[str(W/'deps'),str(V/'deps/browser')]):packages[d.name]=d.version
    save(R/'environment.json',dict(python=sys.version,platform=platform.platform(),versions=packages,accelerator='RTX 6000D',model_loading='offline',document_dependencies='isolated deps and local headless Chromium'))
    save(R/'requirements.txt',''.join(f'{k}=={v}\n' for k,v in packages.items()))
    m=read(D/'encoded.json');w=read(D/'weights.json')
    export('sft_pool',[dict(source=k,raw=v['raw'],too_long=v.get('too_long',0),rows=v['accepted'],inputs=v['tokens'],targets=v['targets'],target_pct=100*v['targets']/2836953) for k,v in m['sft'].items()])
    export('weights',[dict(scale=s,repo=r['repo'],revision=r['revision'],manifest_sha256=r['manifest'],tokenizer_sha256=m['tokenizers'][s]['tokenizer'],template=m['tokenizers'][s]['template'],rendered_sha256=sha(m['tokenizers'][s]['render'])) for s,r in w.items()])
    for s,r in w.items():save(R/f'manifests/{s}.json',read(manifest(s)))
    refs={}
    for r in rows(V/'manifests/sources.jsonl'):
        rev=r.get('revision');url=r['url'].split('?')[0].split('/resolve/')[0]
        if url.startswith('https://flk.npc'):url='https://flk.npc.gov.cn/'
        refs[rev]=dict(url=url,revision=rev,source_note=r.get('license'))
    export('sources',refs.values())
    save(R/'manifests/data.json',dict(inputs=read(D/'audit.json')['files'],encoded=m['hashes'],v2lock=digest(V/'configs/final_lock.json'),model_configs=signature(),evidence=read(D/'audit.json')['cache'],visibility=digest(D/'visibility.json')))
    save(R/'protocol.json',cfg)
    save(R/'data_card.md','''# 数据卡与复建边界

## 研究对象与版本

本地 Qwen3.5 官方后训练模型仅用文本接口，Base 未加载本项目 LoRA。权重清单见 manifests 和 tables/weights.csv。三套 tokenizer.json 相同。0.8B 的 Jinja 默认分支与另外两个尺度不同，显式关闭思考后实际提示一致。27B 重新编码与另两份 5M 和 mix20k 数组的 SHA-256 分别相同。模型预训练是否接触公开题目未知。

## 训练池

法规正文来自 twang2218/chinese-law-and-regulations。22,552 份原始文档去重 55 份，隔离历史留出 69 份。按标题族及近重复分组，训练、开发、测试为 21,984、224、220 份。训练按 SHA256(7/doc/ + ID) 排序，脱敏并加 EOS，截取首 5,000,000 输入位置，末位设 EOS。涉及 1,754 份文档，最后一份可能只使用前缀。长度 2,048 的 2,442 段共有 4,997,558 个下一个 token 目标。CAIL 案情及 Word 补充材料不进主线 CPT。超过一轮后从头继续，输入曝光与唯一位置分别核算。

SFT 原池 20,000 条，排除 1,161 条超长记录。监督 assistant 答案与结束符，其他位置忽略。18,839 条合计 10,848,082 输入位置，2,836,953 个标签。来源及剔除数见 tables/sft_pool.csv。案例要旨和理由标签长，STARD 的 436 条短回答仅含 3,665 个标签。各阶段实际读入的样本和目标以事件日志为准。GRPO 排除 12 条超长提示，保留 337 选择、338 联合预测、313 引用。引用按规范化法名、条号及层级计分，选择题判精确字母，联合预测取两个集合 F1 的均值。备选 DPO 过滤后 1,978 对，没有作为本轮 GRPO 的父模型。

## 留出与测量

- STARD 官方 train 自建留出。官方 dev 及历史识别出的题目已隔离。756 条合格记录中按金标数分层留出 150 条，另固定 64 条开发题。输出必须整段解析为一条匹配引用。嵌套书名号规范化，保留条、之一、款和项的差异。仅评分器读取测试答案。
- CMMLU 从测试分区按学科抽样 300 题，排除名称含 law 或 jurisprudence 的科目，仍可能包含道德及法律基础内容。只接受单个正确字母。B/F 强制加证据的差值用于检索干扰。闭卷与 A 的变化才用于衡量遗忘。通用开发 PPL 抽取不含答案的题干和四项文本。
- 36 道不可回答题用未发放标识生成。三种申请模板各 12 题。问题缺实际收件或签收时间所需的个案证据。严格拒答去除首尾空白及句号后等于“资料不足”。本轮使用 Codex 与 DeepSeek 双模型审核，未组织人工标注。正向过拒答、正则代理、模型判定分别报告，见 review/README.md。模板同质性会缩小题目重采样区间的解释范围。
- 法规检索库为 BAAI/bge-m3 冻结向量索引，605,625 个片段。查询是题面，top-3 仅取法规。保留公开法条，排除案例检索与问答库。按原始题面散列核查缓存与 SQLite 证据正文。486 题离线重渲染均容纳三个完整片段，运行时再核验提示散列。检索缓存的历史耗时不计入本轮占卡。
- 训练、开发、测试按问题或案件组核验。训练案例索引 3,907 组与留出无交集。历史已观察 V2 测试结果，本研究是后续研究。4B CAIL 300 题来自原锁定矩阵，追加 100 题按新散列顺序从剩余 31,585 题抽取，已核查项目可见的历史预测，仍按探索性处理。

- [LawBench](https://github.com/open-compass/LawBench) 沿用 V2 锁定输入的 1-2、2-4、2-8、3-6 四项，每项 75 题。核对 300 个不同的问题、ID 与分组，排除与训练、开发和案例库的分组交集。版本见 tables/sources.csv。使用原题闭卷生成，最多 96 token，按唯一选项或主题匹配。题目可能已在历史评测中出现，仅用于探索迁移。遵守各子来源许可，题面与回答留在私有工作区。

## 输出格式敏感性分析

保留原评分、模型选择及六项校正比较。另对同一批输出事后计分。STARD 首先删除全部空白，再去掉末尾连续的中英文句号（。与 .），仍需整段解析成一个匹配的法条。CMMLU 取回答里出现的大写 A 至 D 的集合，仅含正确字母时给分，重复同一字母不扣分。这项诊断可能受解释中的字母影响，不能隔离知识变化。format_scores.csv 中 no_space 仅删空白，format_paired.csv 中 normalized 对应各任务的完整诊断。逐项区间使用原有分层配对方法，不改变主假设。

Codex 对既有的 30 份问答重新判定个案事实捏造，与原判对照。未引入新的人类评审者，未更改原标签。仅提供汇总结果。

## 使用与分发

见 tables/sources.csv 中的版本和来源记录。保持原始许可与子来源限制。案例快照、题面、金标、缓存、生成内容、原始盲审表和适配器只留在受控工作区。经作者授权，第二评审只接收虚构负控的题型与去编号回答，未接收其他测试集、身份信息或首评标签。案情脱敏不能保证完全消除可识别信息。禁止据研究结果直接作出司法决策。公开包只提供代码、汇总表和获取指引。缺少授权快照时不能声称逐字节复现。''')
if __name__=='__main__':main()
