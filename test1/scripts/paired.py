"""Paired, stratified bootstrap for predefined contrasts on the frozen test set."""
import json
import random
from pathlib import Path
from statistics import mean

def contrasts(results,winner):
    pairs=[('sft','base'),('cpt_sft','sft'),('dpo','sft'),('base+rag','base'),(winner+'+rag',winner),(winner+'+rag','base+rag')]
    summary=[]
    for a,b in pairs:
        def scores(method):
            return {v['id']:v for v in map(json.loads,(results/f'test_{method}.jsonl').read_text().splitlines())}
        left,right=scores(a),scores(b)
        assert left.keys()==right.keys()
        by_kind={k:[] for k in ('domain','unknown','general')}
        for key,x in left.items():
            by_kind[x['kind']].append(int(x['correct'])-int(right[key]['correct']))
        rng=random.Random(7103)
        boot=sorted(mean(mean(rng.choices(v,k=len(v))) for v in by_kind.values()) for _ in range(2000))
        summary.append(dict(method=a,comparator=b,macro_delta=mean(mean(x) for x in by_kind.values()),low=boot[49],high=boot[1949]))
    return summary
