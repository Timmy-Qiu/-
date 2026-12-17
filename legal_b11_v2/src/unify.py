"""Apply linked-group exclusions engine across original sources before building instructions."""
import collections,json,zipfile,re
import numpy as np
from laws import W,norm,sha,shingles
from benchmarks import write
# Fully populated MinHash signatures avoid empty-bin collisions for short questions.
_rng=np.random.default_rng(7)
_MULT=_rng.integers(1,2**63,size=64,dtype=np.uint64)*2+1
_SHIFT=_rng.integers(0,2**63,size=64,dtype=np.uint64)
def signature(h):
    sig=np.full(64,np.iinfo(np.uint64).max,dtype=np.uint64)
    for start in range(0,len(h),2048):
        vals=h[start:start+2048,None]*_MULT+_SHIFT
        np.minimum(sig,vals.min(axis=0),out=sig)
    return [v.tobytes() for v in sig.reshape(16,4)]
def records(path):
    with path.open() as f:
        for l in f:yield json.loads(l)
def main():
    rows=[];strings=[];parents=[];ids={};bands=collections.defaultdict(list)
    def root(i):
        while parents[i]!=i:parents[i]=parents[parents[i]];i=parents[i]
        return i
    def link(i,j):
        a,b=sorted([root(i),root(j)]);parents[b]=a
    exact={};hashed={}
    def add(r,txt):
        s=norm(txt);i=len(rows);rows.append(r);strings.append(s);parents.append(i)
        for key in r.get('case_keys',[]):
            if key in ids:link(i,ids[key])
            else:ids[key]=i
        hkey=sha(s)
        if hkey in exact:link(i,exact[hkey]);return
        exact[hkey]=i
        if len(s)<12:return
        h=shingles(s);hashed[i]=h; sig=signature(h);cand={n for j,b in enumerate(sig) for n in bands[j,b]}
        for n in cand:
            if root(i)==root(n):continue
            prev=strings[n]
            # Short questions have few distinct shingles and empty sketch bins.
            if len(prev)<.5*len(s) or len(s)<.5*len(prev):
                if min(len(s),len(prev))<128:continue
            g=hashed[n]
            if min(len(g),len(h))<128 and min(len(g),len(h))<.85*max(len(g),len(h)):continue
            inter=len(np.intersect1d(h,g,assume_unique=True))
            if inter/(len(h)+len(g)-inter)>=.85 or (min(len(g),len(h))>=128 and inter/min(len(g),len(h))>=.95):link(i,n)
        for j,b in enumerate(sig):
            if b!=b'\xff'*32:bands[j,b].append(i)
    # Contamination screen stores hashes/sketches of evaluation prompts only.
    with zipfile.ZipFile(W/'raw/LawBench/release.zip') as z:
        for path in z.namelist():
            if '/data/zero_shot/' in path and path.endswith('.json'):
                for j,r in enumerate(json.loads(z.read(path))):
                    add(dict(source='protected',id='lb-'+path+'-'+str(j)),r['question'])
    for r in records(W/'splits/benchmark_test_inputs.jsonl'):
        add(dict(source='protected',id=r['id']),r['question'])
    for r in records(W/'processed/cail.jsonl'):add(r,r['text'])
    for key in ['cases','other']:
        for r in records(W/f'processed/{key}_unsplit.jsonl'):add(r,r['text'])
    for r in records(W/'splits/stard_development.jsonl'):
        r['text']=r.pop('question');add(r,r['text'])
    groups=collections.defaultdict(list)
    for i in range(len(rows)):groups[root(i)].append(i)
    kept=[];counts=collections.Counter()
    for pos in groups.values():
        vals=[rows[i] for i in pos]
        if any(r['source']=='protected' for r in vals):
            counts['removed_protected']+=sum(r['source']!='protected' for r in vals);continue
        # Retain official held-out CAIL ahead of other derived sources.
        priority={'cail':0,'cases':1,'stard':2,'summary':3,'disc':4,'fuzi':5}
        chosen=min(vals,key=lambda r: (0 if r.get('split')=='test' else 1 if r.get('split')=='dev' else 2,priority[r['source']],r['id']))
        counts['removed_related']+=len(vals)-1
        kept.append(chosen)
    chosen_groups=collections.defaultdict(list)
    for r in kept:
        source=r['source']
        if source in ('cases','fuzi','disc','summary'):
            chosen_groups[(source,r.get('category',''))].append(r)
        if source=='stard' and r['split']=='train':r['task']='grpo' if int(sha('7/'+r['id'])[:8],16)%5==0 else 'sft'
    for (source,_),pool in chosen_groups.items():
        pool.sort(key=lambda r:sha('7|'+r['group_id']))
        n=len(pool);nt=round(n*(.2 if source=='cases' else .05));nv=round(n*(.1 if source=='cases' else .05))
        for i,r in enumerate(pool):
            r['split']='test' if i<nt else 'dev' if i<nt+nv else 'train'
            r['task']='eval'
            if r['split']=='train':
                frac=(i-nt-nv)/max(1,n-nt-nv)
                r['task']=('sft' if frac<.8 else 'dpo' if frac<.9 else 'grpo') if source=='cases' else 'sft'
    write('source_groups.jsonl',kept)
    stats=collections.Counter((r['source'],r['split'],r['task']) for r in kept)
    (W/'manifests/groups.json').write_text(json.dumps(dict(counts={'/'.join(k):v for k,v in stats.items()},exclusions=counts,seed=7),ensure_ascii=False,indent=2))
if __name__=='__main__':main()
