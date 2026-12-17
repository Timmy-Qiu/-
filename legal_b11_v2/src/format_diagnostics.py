"""Describe strict-output failures without altering scored predictions or labels."""
from collections import Counter
import csv,json
from pack import W,digest
from score import records,csvfile
from pathlib import Path

def category(row):
    value=row['prediction'].strip()
    if not value:return 'empty'
    if row['source']=='CMMLU':
        return 'valid' if value in ('A','B','C','D') else 'other'
    try:
        obj=json.loads(value)
        return 'valid' if isinstance(obj,dict) else 'other_type'
    except ValueError:
        if value.startswith('```'):return 'code_fence'
        if value.startswith('{'):
            try:
                obj,offset=json.JSONDecoder().raw_decode(value)
                if isinstance(obj,dict) and offset<len(value):return 'trailing'
            except ValueError:pass
            return 'broken_object'
        return 'other'

def main(final=False):
    base=W/'results/progress'
    if final:
        base=W/'results'
        lock=json.loads((W/'configs/final_lock.json').read_text())
        rec={}
        for scale,stage,conditions in lock['combinations']:
            for condition in conditions.split(','):
                receipt,=(base/'test'/scale/stage/condition).glob('*/complete.json')
                rec[str(receipt.relative_to(W))]=digest(receipt)
    else:
        rec=json.loads((base/'receipts.json').read_text())
    rows=[]
    for rel,h in rec.items():
        p=W/rel
        assert digest(p)==h and digest(p.parent/'predictions.jsonl')==json.loads(p.read_text())['sha256']
        scale,stage,cond=p.parts[-5:-2]
        for src,cap in [('cail',256),('CMMLU',96)]:
            panel=[r for r in records(p.parent/'predictions.jsonl') if r['source']==src]
            assert len(panel)==300
            failed=[r for r in panel if category(r)!='valid']
            types=Counter(map(category,failed))
            rows.append(dict(scale=scale,stage=stage,condition=cond,source=src,n=len(panel),valid=len(panel)-len(failed),
                             invalid=len(failed),hit_cap_invalid=sum(r['output_tokens']==cap for r in failed),
                             question_truncated_invalid=sum(r['question_truncated'] for r in failed),
                             **{name:types[name] for name in ('empty','code_fence','trailing','broken_object','other_type','other')}))
    csvfile(base/'output_format.csv',rows)
    return rows
if __name__=='__main__':main()
