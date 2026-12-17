# 中文法律大模型的训练与检索实验

邱天一 · CSC 5051 期末项目 · 2026 年 12 月 17 日

[完整实验报告](report/test4/README.md) · [数据卡](report/test3_b11_budget/data_card.md) · [数据来源与版本](report/test4/evidence/v3/sources.csv) · [实验结果](report/test4/evidence/v3/main.csv)

在相同的训练时间预算下，直接监督微调、先做法规继续预训练、加入在线奖励优化，哪种路线更适合法条引用？项目使用 Qwen3.5 的 0.8B、4B 和 27B 三种规模，同时检验检索对不同模型的影响。

## 关键结果

V3 主实验在同一组 150 道 STARD 题上统计严格法条命中数。每列是一种独立条件。

| 模型 | 基座闭卷 A | 基座加检索 B | 直接监督微调闭卷 C |
| --- | ---: | ---: | ---: |
| 0.8B | 2 | 33 | 13 |
| 4B | 45 | 48 | 63 |
| 27B | 73 | 48 | 75 |

加入检索后，0.8B 基座多命中 31 题，27B 基座少命中 25 题。训练路线对照中，用部分预算做继续预训练或在线奖励优化，相对直接监督微调的六项差值在多重比较校正后区间均包含零。详见[配对比较](report/test4/evidence/v3/paired.csv)。

## 实验过程

| 阶段 | 研究内容 | 记录 |
| --- | --- | --- |
| 早期 | 法规查表、多尺度基线 | [实验矩阵](reports/matrix.csv) · [脚本](shared/scripts) |
| 阶段一 | 开卷与闭卷生成、检索诊断 | [阶段报告 PDF](report/test1/report.pdf) |
| 阶段二 | 训练数据核查、偏好优化和生成评估 | [阶段报告 PDF](report/test2/report.pdf) · [V2 代码](legal_b11_v2/src) · [配置](legal_b11_v2/configs) |
| 阶段三 | 等 GPU 时间对照、多种子复验和扩展实验 | [研究报告](report/test3_b11_budget/report_zh.md) · [V3 代码](legal_b11_budget_v3/src) · [配置](legal_b11_budget_v3/configs) |
| 期末汇总 | 训练成本、评分复核与局限 | [总报告](report/test4/README.md) · [原始统计表](report/test4/evidence) |

阶段报告保留当时的进度。最终统计以期末汇总为准。V2、V3 共完成 55 个训练阶段和 21,607 次更新，更新用时 38.01 小时。全项目累计作业和补充计时 166.11 小时，包含同卡并行。对于有完整时间区间和卡号的 V2、V3 作业，按卡合并重叠区间后为 118.24 卡时。

## 核验与复现范围

在仓库根目录运行 `python3 verify.py` 即可从 CSV 复算训练阶段数、更新步数、用时和上表命中数。只需 Python 3 标准库，无需 GPU。可进一步查看 [V2 训练记录](report/test4/evidence/v2/complete_training.csv)、[V3 训练记录](report/test4/evidence/v3/stages.csv) 和[作业计时](report/test4/evidence/jobs.csv)。

仓库保留实验代码、配置、数据来源、汇总指标及报告。受限题面、原文、逐条预测、权重、索引和缓存未随仓库分发。报告中标为“原工作区”的材料仅在本地保留。完整重训及逐条复核需要另行取得对应数据与模型，恢复脚本所用的本地路径和环境。可参考 [V3 依赖记录](report/test3_b11_budget/requirements.txt)。

## 课程致谢

感谢香港中文大学（深圳）2026 年秋季学期 CSC5051《自然语言处理》的授课教师和助教团队。本项目选自课程的 [B11 垂直模型课题](https://nlp-course-cuhksz.github.io/final-project.html?lang=zh-CN#B11)。[期末项目研究指南](https://nlp-course-cuhksz.github.io/final-project.html?lang=zh-CN#playbook)对公平比较和保留负面结果的建议，帮助我在相同的 GPU 时间预算下比较训练路线，也促使我进一步分析检索为何能提高 0.8B 模型的法条命中率，却降低了 27B 模型的命中率。
