import collections,json,re
from laws import W,sha
from unify import records
from prepare import cite
from citation_v2 import citation
from pack import digest
def main():
    pool=list(records(W/'splits/dpo2k_with_cases.jsonl'));ids={r['group_id'] for r in pool}
    parent={r['group_id']:r for r in records(W/'splits/source_groups.jsonl') if r['group_id'] in ids}
    rows=[];lengths=collections.Counter();problems=[]
    for r in pool:
        source=parent[r['group_id']];assert source['split']=='train' and source['task']=='dpo'
        if r['source']=='cases':
            allowed={citation(cite(s)) for s in source['gold']};good=citation(r['chosen']);bad=citation(r['rejected']);ok=good in allowed and bad not in allowed and good[0]==bad[0]
        else:
            good=json.loads(r['chosen']);bad=json.loads(r['rejected']);ok=good==source['gold'] and len(set(bad['articles'])-set(good['articles']))==1 and {k:v for k,v in bad.items() if k!='articles'}=={k:v for k,v in good.items() if k!='articles'}
        if not ok:problems.append(r['id'])
        diff=len(r['chosen'])-len(r['rejected']);lengths[diff]+=1
        if len(rows)<100:rows.append(dict(id=r['id'],source=r['source'],verified_parent=ok,changed_label=True,chosen_minus_rejected_chars=diff,error_type=r['error_type']))
    assert not problems
    (W/'manifests/preference_audit_100.json').write_text(json.dumps(dict(sample=rows,full_pool=len(pool),full_invalid=len(problems),length_difference_histogram=lengths,preference_sha256=digest(W/'splits/dpo2k_with_cases.jsonl'),scope='程序核对父记录、错误类型与长度；非人工评分'),ensure_ascii=False,indent=2))
if __name__=='__main__':main()
