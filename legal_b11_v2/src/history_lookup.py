"""Recount archived lookup answers for a provenance-labelled historical appendix."""
import csv
import json
import math

from pack import W, digest
from unify import records


def main():
    rows=[]
    links=[]
    for series,scale in [('test2','0.8B'),('test3','4B'),('test1','27B')]:
        directory=W.parent/series/'results'
        path=directory/'test_metrics.json'
        metrics=json.loads(path.read_text())
        links.append(f'[{scale} 旧汇总](../../{series}/results/test_metrics.json)')
        expected=None
        for stage,summary in metrics.items():
            pred=directory/f'test_{stage}.jsonl'
            answers=list(records(pred))
            ids={r['id'] for r in answers}
            assert len(ids)==len(answers) and (expected is None or ids==expected)
            expected=ids
            for kind in ('domain','unknown','general'):
                values=[r['correct'] for r in answers if r['kind']==kind]
                assert values and all(type(v) is bool for v in values)
                rate=sum(values)/len(values)
                assert math.isclose(rate,summary[kind])
                rows.append(dict(scale=scale,stage=stage,kind=kind,n=len(values),correct=sum(values),
                                 accuracy=rate,prediction_path=str(pred.relative_to(W.parent)),
                                 prediction_sha256=digest(pred),summary_sha256=digest(path)))
    with (W/'results/historical_lookup.csv').open('w') as f:
        writer=csv.DictWriter(f,fieldnames=rows[0])
        writer.writeheader()
        writer.writerows(rows)
    lines=['# 历史查表实验附录','','旧实验用法规完整标题查询公布日期、施行日期和发布机关，并另测拒答及加法。以下从旧逐题输出重新计数，沿用旧评分标签。各尺度和方法的分母及原文件 SHA-256 见底表。','','| 旧模型 | 旧方法 | 查表命中 / 题数 |','|---|---|---:|']
    for r in rows:
        if r['kind']=='domain':
            lines.append(f"| {r['scale']} | {r['stage']} | {r['correct']} / {r['n']} |")
    lines+=['','本轮 STARD 自由引用和留出案例的评测结果另表报告。','',
            '[历史逐项统计](../results/historical_lookup.csv) · '+' · '.join(links)]
    (W/'reports/historical_lookup_zh.md').write_text('\n'.join(lines)+'\n')


if __name__=='__main__':
    main()
