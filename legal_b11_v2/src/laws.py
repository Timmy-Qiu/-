"""Deduplicate statute revisions, reserve historical families, and split by connected group."""
import hashlib,json,os,re,unicodedata,collections
from pathlib import Path
import numpy as np
import pyarrow.parquet as pq
W=Path(os.environ['W'])
def sha(s): return hashlib.sha256(s.encode()).hexdigest()
def norm(s): return re.sub(r'[\W_]+','',unicodedata.normalize('NFKC',s))
def family(s): return norm(re.sub(r'\([^)]*\)|\[[^]]*\]|【[^】]*】','',unicodedata.normalize('NFKC',s)))
def shingles(s):
    a=np.frombuffer(s.encode('utf-32-le'),dtype='<u4').astype(np.uint64)
    if len(a)<5: return np.array([int(sha(s)[:16],16)],dtype=np.uint64)
    h=a[:-4].copy()
    for i in range(1,5): h=h*1000003+a[i:len(a)-4+i]
    h^=h>>30; h*=np.uint64(0xbf58476d1ce4e5b9); h^=h>>27; h*=np.uint64(0x94d049bb133111eb); h^=h>>31
    return np.unique(h)
def signature(h):
    sig=np.full(64,np.iinfo(np.uint64).max,dtype=np.uint64)
    np.minimum.at(sig,(h%64).astype(int),h)
    return [v.tobytes() for v in sig.reshape(16,4)]
def main():
    path=next((W.parent/'test1/data/chinese_law_and_regulations/data').glob('*.parquet'))
    rows=pq.read_table(path).to_pylist()
    forbidden=set(json.loads((W.parent/'cpt_fulltext_v1/audit/isolation_rules.json').read_text())['old_protected_title_families'])
    parents={}; buckets=collections.defaultdict(list); seen={}; records=[]; connected=0; duplicates=0
    def root(k):
        parents.setdefault(k,k)
        while parents[k]!=k:
            parents[k]=parents[parents[k]]; k=parents[k]
        return k
    def union(k,t):
        a,b=sorted([root(k),root(t)]);parents[b]=a
    for r in rows:
        title=r['title'] or ''; body=(r['content'] or '').strip(); fam=family(title); txt=norm(body)
        if not fam or len(txt)<30: continue
        key=sha(txt)
        if key in seen:
            union(fam,records[seen[key]][0]); duplicates+=1; continue
        h=shingles(txt); bands=signature(h)
        candidates=set(n for j,b in enumerate(bands) for n in buckets[j,b])
        for n in candidates:
            other,old,_=records[n]
            if root(other)==root(fam): continue
            a=shingles(old); overlap=len(np.intersect1d(h,a,assume_unique=True))
            if overlap/(len(h)+len(a)-overlap)>=0.85 or (min(len(h),len(a))>=128 and overlap/min(len(h),len(a))>=0.95):
                union(other,fam);connected+=1
        i=len(records);seen[key]=i
        for j,b in enumerate(bands): buckets[j,b].append(i)
        records.append((fam,txt,r))
    excluded={root(s) for s in forbidden}
    groups=sorted({root(f) for f,_,_ in records}-excluded,key=lambda f:sha('7|'+f))
    n=round(len(groups)*0.01); splits={g:('test' if i<n else 'dev' if i<2*n else 'train') for i,g in enumerate(groups)}
    counts=collections.Counter(); paths={}
    try:
        for split in ('train','dev','test','index'):
            paths[split]=(W/f'processed/laws_{split}.jsonl.part').open('w')
        for fam,txt,r in records:
            g=root(fam); body=r['content'].strip(); key=sha(txt); title=r['title']
            split=splits.get(g,'historical_holdout')
            obj=dict(id='law-'+key,source='laws',source_id=key,group_id='lf-'+sha(g),split=split,task='cpt',text=title+'\n'+body,title=title,sha256=sha(body),version=str(r['publish_date']),parent_ids=[],office=r['office'],status=r['status'],effective_date=str(r['effective_date']))
            line=json.dumps(obj,ensure_ascii=False)+'\n'
            paths['index'].write(line);counts[split]+=1
            if split in splits.values(): paths[split].write(line)
    finally:
        for p in paths.values():p.close()
    for file in paths.values():Path(file.name).replace(Path(file.name).with_suffix(''))
    (W/'manifests/laws_split.json').write_text(json.dumps(dict(seed=7,input=len(rows),counts=counts,eligible_groups=len(groups),duplicates=duplicates,near_group_links=connected,excluded_historical_groups=len(excluded),history='历史暴露未知'),ensure_ascii=False,indent=2))
if __name__=='__main__': main()
