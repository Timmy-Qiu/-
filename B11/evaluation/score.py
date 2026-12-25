"""Usage: python3 evaluation/score.py private/test_gold.jsonl predictions.jsonl"""
import sys,json
from pathlib import Path
sys.path.insert(0,str(Path(__file__).resolve().parents[1]/'legal_b11_budget_v3/src'))
from common import cite
from eval_citation import citation
def keyed(path):
    rows=list(map(json.loads,Path(path).read_text().splitlines()))
    data={x['id']:x for x in rows}
    assert len(rows)==len(data) and rows
    return data
gold,pred=map(keyed,sys.argv[1:])
assert pred.keys()<=gold.keys()
hits=0
for u,x in gold.items():
    keys={citation(cite(k)) for k in x['gold']}-{None}
    hits+=int(citation(pred.get(u,{}).get('prediction','').strip()) in keys)
print(f'{hits}/{len(gold)} = {hits/len(gold):.4%}, missing {len(gold)-len(pred)}')
