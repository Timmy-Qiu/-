"""用标准库核算期末报告中的阶段数、更新数、用时和命中数。"""
import csv
from pathlib import Path

def rows(name):
    with (Path(__file__).resolve().parent / 'report/test4/evidence' / name).open(encoding='utf-8-sig') as f:
        return list(csv.DictReader(f))

v2 = rows('v2/complete_training.csv')
v3 = rows('v3/stages.csv')
steps = sum(int(r['steps']) for r in v2 + v3)
hours = sum(float(r['update_h']) for r in v2) + sum(float(r['effective_s']) for r in v3) / 3600
jobs = rows('jobs.csv')
total = sum(float(r['seconds']) for r in jobs) / 3600
print(len(v2), len(v3), steps, round(hours, 2), len(jobs), round(total, 2))
if (len(v2), len(v3), steps, round(hours, 2), len(jobs), round(total, 2)) != (27, 28, 21607, 38.01, 328, 166.11):
    raise ValueError('训练或计时统计与报告不符')
main = rows('v3/main.csv')
for scale, expected in [('0.8B',[2,33,13]), ('4B',[45,48,63]), ('27B',[73,48,75])]:
    subset = [r for r in main if r['scale'] == scale and r['method'] in 'ABC']
    counts = {r['method']:int(r['stard_count']) for r in subset}
    if len(subset) != 3 or any(int(r['stard_n']) != 150 for r in subset) or [counts[k] for k in 'ABC'] != expected:
        raise ValueError(scale)
    print(scale, counts)
