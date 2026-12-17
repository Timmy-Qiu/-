"""Write the training proposal from measured artifacts, without starting training."""
import json,math,time
from pathlib import Path
R=Path('/projects/qty/cpt_fulltext_v1')
s=json.loads((R/'data/stats.json').read_text())
b=json.loads((R/'benchmark/speed.json').read_text())
v=json.loads((R/'audit/verification.json').read_text())
i=json.loads((R/'audit/independent_data_check.json').read_text())
assert b['weights_updated']
chosen=next(q for q in b['runs'] if q['length']==1024)
rate=chosen['tokens_per_second']
train=s['splits']['train']['tokens_including_eos']
val=s['splits']['validation']['tokens_including_eos']
load=b['load_and_prepare_seconds'];save=b['adapter_save_seconds'];warmup=chosen['warmup_seconds']
options=[]
for minutes in (10,15,20,30,60):
    # Reserve 10% of wall time for validation/checkpointing; assume 80% of short warm throughput.
    seconds=max(0,minutes*60*.9-load-save-warmup)
    tokens=int(seconds*rate*.8)
    options.append(dict(cpt_wall_minutes=minutes,planned_tokens=tokens,corpus_fraction=tokens/train,planning_rate_tokens_per_second=rate*.8))
plan=dict(model=b['model'],gpu=b['physical_gpu'],measured_warmup_seconds=warmup,benchmark_process_seconds=b['process_seconds'],scope='Data preparation plus independent throughput measurement completed. No formal CPT run launched.',suggested_initial_cpt_minutes=30,sequence_length=1024,microbatch=1,gradient_accumulation=2,lora_rank=8,lora_alpha=16,lora_targets=['q_proj','v_proj'],quantization='NF4 double quant, BF16 compute',lr_start=2e-5,lr_search=[1e-5,2e-5,5e-5],seed=20261210,gradient_clipping=1.0,optimizer='AdamW',scheduler='cosine with 3% warmup',options=options,full_epoch_warm_hours=train/rate/3600,full_epoch_conservative_hours=train/(rate*.8)/3600,validation='Use frozen validation title groups; fixed hash-selected subset <=65536 tokens for periodic loss, full validation loss at end if budget permits. Reserve checkpoint/validation wall time explicitly.',checkpoint='Save every 5 minutes inside formal-only run directory; retain latest and best validation loss snapshots with optimizer and RNG. Do not use benchmark-only adapter.',comparisons='For a strict 30-minute training-chain comparison, predeclare SFT=30 minutes, CPT+SFT=20+10 minutes, SFT+DPO=15+15 minutes; use same base and frozen task splits. These allocations are proposals, not measured outcomes. GPU loading/evaluation costs should be recorded separately and consistently.',notes=['Short probe reports warm training throughput; shared-host load, cold compilation, checkpointing and evaluation change total wall time.','Larger corpus does not guarantee higher downstream accuracy. Compare CPT held-out loss AND original downstream tests after SFT.','Use a deterministic seeded shuffled document/chunk iterator; concatenate with EOS into fixed 1024-token blocks, separately within train/validation.','Start from frozen official model for a new controlled experiment; never overwrite old adapters or results. Benchmark-only adapter must not seed formal training.'])
(R/'reports').mkdir(exist_ok=True)
(R/'configs').mkdir(exist_ok=True)
(R/'configs/proposed_cpt.json').write_text(json.dumps(plan,ensure_ascii=False,indent=2)+'\n')
lines=['CPT 全文数据与继续预训练方案','',f'输出目录：{R}','状态：数据准备与速度短测完成；未启动正式 CPT。','',
'一、可用数据',f'训练：{s["splits"]["train"]["documents"]:,} 个文档组，{s["splits"]["train"]["chunks"]:,} 个片段，{train:,} input token（含 EOS）。',f'验证：{s["splits"]["validation"]["documents"]:,} 个文档组，{s["splits"]["validation"]["chunks"]:,} 个片段，{val:,} input token（含 EOS）。',f'分块上限：1024 token；实际 tokenizer：Qwen3.5-27B；结构化库 revision：{s["structured_revision"]}。','文档计数为文档去重后数量，个别文档可能因所有片段重复而不产生保留片段；各来源 token 见 data/stats.json。','分块前覆盖完整正文；去重删除的片段逐条记于 audit/chunk_dedup.jsonl。训练文本保留标题；存在的公布日、施行日和发布机关才写入，不把缺失值作为文字。','',
'二、来源与版本','已有法规：twang2218/chinese-law-and-regulations，使用正文 content，仓库标注 Apache-2.0；原始 Parquet SHA-256 记录于 data/stats.json。','结构化法律与案例：https://github.com/lttxzmj/chinese-law-dataset；整理部分声明 CC0-1.0；使用固定 commit 的原始 JSON，不执行其代码。','法规仅选数据快照标注有效/生效者；这不等于核验当前法律效力。案例保留历史说理，不把历史引用自动视为现行法。','',
'三、去重与测试隔离','标题统一 Unicode、移除括号版本说明后分组；同标题优先较新公布日期，再优先更长正文。全文规范化精确去重；分块精确去重；SimHash 候选加字符 5-gram Jaccard>=0.90 近重复去重。近重复检索不是语义全覆盖保证。','旧法规验证/测试的 48 个文档标题家族排除；额外扫描其全文采样的 64 字符片段，命中则排除整份候选文档。','B11 是问题留出，允许学习公开法条；STARD dev 问题中 >=16 个规范化字符的完整问题作为禁入文本扫描。CPT 数据仅从法规/案例正文产生，不从问答金标准产生。','新增 CPT 验证约占标题组 5%；先划分后分块，全局去重优先保留验证片段，避免重复内容流入训练。','个人信息规则仅涵盖手机号、身份证号、邮箱模式；公开案例中的人名与地址可能仍存在。',f'已验证 {v["original_files_unchanged"]} 个旧实验文件哈希未变；新增训练/验证标题交集为 0；精确重复片段为 0。',f'全部保留片段已核对原文切片；另抽样 {i["tokenizer_recount_sample"]} 个片段重新分词核对长度。','',
'四、单卡速度短测',f'模型 {b["model"]}，物理 GPU {b["physical_gpu"]}；NF4、BF16、LoRA rank 8，仅 q_proj/v_proj。',f'微批量 1，梯度累积 2；每种长度 2 个预热更新 + 6 个计量更新。模型载入与低比特准备 {load:.2f} 秒。']
for q in b['runs']:
    lines.append(f'长度 {q["length"]}：{q["tokens_per_second"]:.1f} input token/s；峰值分配 {q["peak_allocated_gib"]:.2f} GiB；测量 {q["measured_seconds"]:.2f} 秒。')
lines+=['已检查损失与梯度有限且非零、适配器权重确有变化。短测适配器只保存在 benchmark/benchmark_only_adapter，不能当作正式成果或正式训练起点。',f'短测进程总耗时 {b["process_seconds"]:.2f} 秒，约 {b["process_seconds"]/3600:.4f} 单卡小时，单独记录，不改写旧实验账本。',
'短测不含完整验证；共用主机，吞吐非独占设备保证。','',
'五、预算建议',f'全训练池一遍：热态理想估算 {plan["full_epoch_warm_hours"]:.2f} GPU 小时；按吞吐八折约 {plan["full_epoch_conservative_hours"]:.2f} 小时，另加验证与保存。','建议首轮 CPT 阶段先设 30 分钟上限；不要求把全库跑完。以下已预留 10% 墙钟给验证/保存，并将热态吞吐按八折估算：']
for q in options:lines.append(f'CPT {q["cpt_wall_minutes"]} 分钟：约 {q["planned_tokens"]:,} token，即训练池的 {q["corpus_fraction"]:.2%}。')
lines+=['初始学习率 2e-5，候选 1e-5/2e-5/5e-5；固定种子 20261210；1024 长度，批量 1、累积 2；AdamW，梯度裁剪 1.0，3% warmup 后 cosine。','用固定的最多 65,536 token 验证子集定期测 loss，预算允许时末尾测全验证集。每 5 分钟保存新目录内的完整检查点，保留最新与验证最优版本。','作业要求等 GPU 训练时间，正式主实验应另建新的 30 分钟整链对照：纯 SFT 30 分钟、CPT 20 + SFT 10 分钟、SFT 15 + DPO 15 分钟。三组共用同一基座与冻结任务集，分配在运行前固定。模型加载及评估成本另列，并统一统计口径。','上述三条 30 分钟训练链合计至少 90 GPU 分钟，加载与评估还需另计；这是方案，不代表已获批或已执行这些预算。若新增总预算仍为 1 GPU 小时，可改为每链 15 分钟：SFT 15、CPT 10 + SFT 5、SFT 7.5 + DPO 7.5，三链合计 45 分钟，余下 15 分钟给加载、验证与测试，运行前按实际评估耗时再核定。',
'旧实验与新训练均分开报告；更长的 CPT 结果不能冒充原先约 60 秒的等预算结果。','训练效果看领域验证 loss 与 SFT 后领域测试两方面；同时重测通用退化、缺证拒答与引用。增加语料不保证下游提升。','',
'六、复核入口','cd /projects/qty', 'test1/.venv/bin/python -B cpt_fulltext_v1/scripts/prepare_cpt.py verify','test1/.venv/bin/python -B cpt_fulltext_v1/scripts/audit_data.py','data/train.jsonl、data/validation.jsonl：text 字段为可训练纯文本，token_count 含一个 EOS。','data/documents.jsonl：完整来源正文；data/manifest.json：冻结摘要。','configs/proposed_cpt.json：机器可读建议；benchmark/speed.json：实际逐步速度与显存。','正式训练需要使用独立新入口/输出目录，不要直接调用会覆盖旧结果的原训练命令。']
text='\n'.join(lines)+'\n'
(R/'reports/CPT数据与训练方案.txt').write_text(text,encoding='utf-8')
print(text)
