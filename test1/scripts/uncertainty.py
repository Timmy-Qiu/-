"""Wilson score intervals for small binomial task samples, including boundary outcomes."""
import json
import math
from pathlib import Path
def write_intervals(results):
    table={}
    z=1.95996398454
    for path in results.glob('test_*.jsonl'):
        records=[json.loads(line) for line in path.read_text().splitlines()]
        rows={}
        for kind in ('domain','unknown','general'):
            group=[r for r in records if r['kind']==kind]
            n=len(group)
            k=sum(r['correct'] for r in group)
            p=k/n
            center=(p+z*z/(2*n))/(1+z*z/n)
            half=z*math.sqrt(p*(1-p)/n+z*z/(4*n*n))/(1+z*z/n)
            rows[kind]=dict(correct=k,total=n,low=max(0,center-half),high=min(1,center+half))
        table[path.stem.removeprefix('test_')]=rows
    (results/'test_wilson_intervals.json').write_text(json.dumps(table,indent=2))
