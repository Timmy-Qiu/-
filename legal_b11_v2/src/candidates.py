"""Derive fixed-candidate citation controls and evidence-backed case preferences from train groups."""
import collections,json,random,re,zipfile
from pathlib import Path
from laws import W,sha
from reward import citation
from prepare import cite
from benchmarks import write
from unify import records
from pack import digest
def styled(ref):
    name,number,sub,clause,item=ref
    ans=f'《{name}》第{number}条'
    if sub is not None:ans+=f'之{sub}'
    if clause is not None:ans+=f'第{clause}款'
    if item is not None:ans+=f'第{item}项'
    return ans
def main():
    with zipfile.ZipFile(W.parent/'test1/data/stard/release.zip') as z:
        articles=collections.defaultdict(list)
        for line in z.open('STARD-main/data/corpus.jsonl'):
            r=json.loads(line);name=cite(r['name']);ref=citation(name)
            if ref:articles[ref[0]].append((ref,name,str(r['id'])))
    fixed=[];case_pairs=[];review=[]
    for row in records(W/'splits/source_groups.jsonl'):
        if row['split']!='train' or (row['source'],row['task']) not in [('stard','sft'),('cases','dpo')]:continue
        allowed={r for name in row['gold'] if (r:=citation(cite(name))) is not None}
        if not allowed:continue
        gold=next((cite(n) for n in row['gold'] if citation(cite(n)) in allowed),None)
        primary=citation(gold);candidates=sorted((a for a in articles[primary[0]] if a[0] not in allowed),key=lambda r:(abs(r[0][1]-primary[1]),r[1]))
        neg=[];seen=set()
        for ref,name,idx in candidates:
            if ref in seen or tuple(x is None for x in ref[2:])!=tuple(x is None for x in primary[2:]):continue
            if len(styled(ref))!=len(styled(primary)):continue
            neg.append((styled(ref),idx));seen.add(ref)
            if len(neg)==2:break
        if len(neg)<2:continue
        gold=styled(primary)
        lineage=dict(group_id=row['group_id'],source=row['source'],split='train',parent_ids=[row['id']])
        if row['source']=='stard':
            choices=[gold,neg[0][0],neg[1][0]];random.Random(row['id']).shuffle(choices)
            fixed.append(dict(**lineage,id=row['id']+'-choices',task='fixed_citation',prompt=row['text']+'\n从以下三项选一项，仅输出《法名》第X条。\n'+'\n'.join(choices),choices=choices,gold=[gold],negative_ids=[v[1] for v in neg]))
        else:
            case_pairs.append(dict(**lineage,id=row['id']+'-pref',task='citation',prompt=row['text']+'\n引用一条来源案例标明的关联法条，仅输出《法名》第X条。',chosen=gold,rejected=neg[0][0],evidence_ids=[row['id']],error_type='同法近邻错误条号'))
    case_pairs.sort(key=lambda r:sha('7/case_dpo/'+r['id']));pool=case_pairs+list(records(W/'splits/train_dpo.jsonl'))[:2000-len(case_pairs)]
    pool.sort(key=lambda r:sha('7/align/'+r['id']));assert len(pool)==2000
    write('fixed_stard_train.jsonl',fixed);write('dpo2k_with_cases.jsonl',pool)
    for r in pool[:100]:
        if r['source']=='cail':
            c=json.loads(r['chosen']);n=json.loads(r['rejected']);assert c['articles']!=n['articles'] and {k:v for k,v in c.items() if k!='articles'}=={k:v for k,v in n.items() if k!='articles'}
        else:
            a=citation(r['chosen']);b=citation(r['rejected']);assert a and b and a[0]==b[0] and a!=b
        review.append(dict(id=r['id'],source=r['source'],group_id=r['group_id'],verified_format=True,matched_error_type=True))
    write('preference_review.jsonl',review)
    names=['fixed_stard_train.jsonl','dpo2k_with_cases.jsonl','preference_review.jsonl']
    (W/'manifests/preference_freeze.json').write_text(json.dumps(dict(parent=digest(W/'manifests/freeze.json'),counts=dict(fixed=len(fixed),case_pairs=len(case_pairs),cail_pairs=2000-len(case_pairs),audit=len(review)),files={n:digest(W/'splits'/n) for n in names}),indent=2))
if __name__=='__main__':main()
