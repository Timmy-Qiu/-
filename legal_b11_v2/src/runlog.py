"""Produce a chronological ledger of actual artifacts and saved validation losses."""
import datetime
import json
import os
from pathlib import Path

W = Path(os.environ['W'])


def main():
    artifacts = [
        ('logs/environment.initial.txt', '环境检查'),
        ('manifests/word_import.json', '本地法规导入'),
        ('manifests/word_history.json', '历史法规交叉核验'),
        ('manifests/cail_official_comparison.json', 'CAIL 官方数据逐字段比对'),
        ('manifests/freeze.json', '固定分组与抽样'),
        ('manifests/lineage_index_audit.json', '分组隔离及案例索引逐条核验'),
        ('manifests/sft_mask_audit.json', '监督 token 与标签掩码核验'),
        ('benchmark/speed.json', 'CPT 吞吐实测'),
        ('results/pilot_scales.json', '两个尺度开发集生成'),
        ('results/rerank_cpu_dev_summary.json', '64 题开发集 CPU 重排序'),
        ('processed/test2/full_cpt/freeze.json', '扩展 CPT 语料打包'),
        ('configs/final_lock.json', '最终测试配置冻结'),
        ('results/metrics.csv', '正式评分'),
        ('reports/final_report_zh.md', '正式报告'),
    ]
    rows = sorted((p.stat().st_mtime, name, p.relative_to(W)) for rel, name in artifacts if (p := W / rel).is_file())
    body = ['# 运行记录', '', '时间为 UTC，取自相应产物最后写入时间。', '',
            '| 时间 | 产物 |', '|---|---|']
    for ts, name, path in rows:
        when = datetime.datetime.fromtimestamp(ts, datetime.UTC).strftime('%Y-%m-%d %H:%M:%S')
        body.append(f'| {when} | [{name}]({path}) |')
    body += ['', '## 训练验证记录', '', '| 尺度 | 阶段 | 运行 | 步 | 验证 NLL |', '|---|---|---|---:|---:|']
    for path in sorted((W / 'checkpoints').glob('*/*/*/events.jsonl')):
        scale, stage, run = path.relative_to(W / 'checkpoints').parts[:3]
        for line in path.read_text().splitlines():
            try:
                event = json.loads(line)
            except json.JSONDecodeError:
                continue
            if 'dev_nll' in event:
                body.append(f'| {scale} | {stage} | [{run}]({path.relative_to(W)}) | {event["step"]} | {event["dev_nll"]:.5f} |')
    tmp = W / 'runlog.tmp'
    tmp.write_text('\n'.join(body) + '\n')
    tmp.replace(W / 'runlog.md')


if __name__ == '__main__':
    main()
