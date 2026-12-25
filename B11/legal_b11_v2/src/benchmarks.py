from laws import W,sha,norm,signature,shingles
from cail import redact
import collections,csv,io,json,re,zipfile
import numpy as np
def write(name,rows):
    p=W/'splits'/name;t=p.with_suffix('.part')
    with t.open('w') as f:
        for r in rows:f.write(json.dumps(r,ensure_ascii=False)+'\n')
    t.replace(p)
def sample(strata,n):
    q={k:sorted(v,key=lambda x:sha('7|'+x['id'])) for k,v in strata.items()}
    out=[]
    for i in range(max(map(len,q.values()))):
        for key in sorted(q):
            if i<len(q[key]):out.append(q[key][i])
            if len(out)==n:return out
    return out
def stard():
    root=W.parent/'test1'
    excluded=set(json.loads((root/'results/hybrid_selection.json').read_text())['train_ids'])
    old=[]
    for f in (root/'data/b11').glob('*.json'):
        old.append(norm(f.read_text()))
    for f in (root/'data').glob('*_sft/*.jsonl'):
        for line in f.open():
            d=json.loads(line)
            if 'STARD' in d.get('source','').upper():excluded.add(int(d['id']))
    with zipfile.ZipFile(root/'data/stard/release.zip') as z:
        prefix='STARD-main/data/';qs=json.loads(z.read(prefix+'queries.json'))
        names={v['id']:v['name'] for l in z.open(prefix+'corpus.jsonl') if (v:=json.loads(l))}
        dev={int(l.split(b'\t')[0]) for l in z.read(prefix+'example/dev.query.txt').splitlines()}
        train={int(l.split(b'\t')[0]) for l in z.read(prefix+'example/train.query.txt').splitlines()}
    protected=[];new=[];buckets=collections.defaultdict(list);sets=[]
    for q in qs:
        txt=norm(q['问题'])
        if q['query_id'] in dev|excluded or any(txt in text for text in old):protected.append(q)
        elif q['query_id'] in train and q['match_id']:new.append(q)
    result=[]
    for q in protected+sorted(new,key=lambda r:sha('7|'+str(r['query_id']))):
        txt=norm(q['问题']);h=shingles(txt);bands=signature(h)
        candidates={idx for i,s in enumerate(bands) for idx in buckets[i,s]}
        keep=True
        for idx in candidates:
            g=sets[idx];inter=len(np.intersect1d(h,g,assume_unique=True))
            if inter/(len(h)+len(g)-inter)>=.85 or (min(len(h),len(g))>=32 and inter/min(len(h),len(g))>=.95):keep=False;break
        idx=len(sets);sets.append(h)
        for i,s in enumerate(bands):buckets[i,s].append(idx)
        if not keep or q in protected:continue
        ids=q['match_id'];key='stard-'+str(q['query_id'])
        result.append(dict(id=key,group_id=key,source='stard',task='citation',question=redact(q['问题']),gold=sorted({names[j] for j in ids}),evidence_ids=ids))
    strata=collections.defaultdict(list)
    for r in result:strata[min(3,len(r['gold']))].append(r)
    pick=sample(strata,150);hold={r['id'] for r in pick};remaining=[r for r in result if r['id'] not in hold]
    for i,r in enumerate(remaining):r['split']='dev' if i<64 else 'train'
    write('stard_development.jsonl',remaining)
    return pick,dict(prior_ids_and_prompts=len(protected),eligible=len(result),held=len(pick),basis='官方 train 自建留出；官方 dev 历史已评测')
def main():
    rows,stats=stard()
    with zipfile.ZipFile(W/'raw/LawBench/release.zip') as z:
        for task in ['1-2','2-4','2-8','3-6']:
            path=next(s for s in z.namelist() if s.endswith('/data/zero_shot/'+task+'.json'))
            pool=[]
            for j,q in enumerate(json.loads(z.read(path))):
                k=f'lawbench-{task}-{j}';pool.append(dict(id=k,source='LawBench',task=task,group_id=sha(norm(q['question'])),question=q['instruction']+'\n'+q['question'],gold=q['answer']))
            rows+=sample({task:pool},75)
    with zipfile.ZipFile(W/'raw/cmmlu/cmmlu.zip') as z:
        groups={}
        for name in z.namelist():
            if not name.startswith('test/') or not name.endswith('.csv') or 'law' in name or 'jurisprudence' in name:continue
            subject=name.split('/')[-1][:-4];groups[subject]=[]
            for i,q in enumerate(csv.DictReader(io.StringIO(z.read(name).decode('utf-8-sig')))):
                k=f'cmmlu-{subject}-{i}';groups[subject].append(dict(id=k,source='CMMLU',task=subject,group_id=sha(norm(q['Question'])),question=q['Question']+'\n'+'\n'.join(f'{a}. {q[a]}' for a in 'ABCD'),gold=q['Answer']))
        rows+=sample(groups,300)
    assert len({r['id'] for r in rows})==len(rows)
    write('benchmark_test_inputs.jsonl',({k:v for k,v in r.items() if k not in ('gold','evidence_ids')} for r in rows))
    write('benchmark_test_gold.jsonl',({k:r[k] for k in ('id','gold','evidence_ids') if k in r} for r in rows))
    (W/'manifests/benchmarks.json').write_text(json.dumps(dict(stard=stats,counts=collections.Counter(r['source'] for r in rows)),indent=2,ensure_ascii=False))
if __name__=='__main__':main()
