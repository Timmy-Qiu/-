"""Exclude exact and near-duplicate first-stage training facts across the supervised sources."""
import collections,json,zipfile
import numpy as np
from unify import records,signature
from laws import W,sha,norm,shingles
from pack import digest
def main():
    path=W/'processed/extra_facts_candidates.jsonl'
    candidates=list(records(path));hs=[shingles(norm(r['text'])) for r in candidates];buckets=collections.defaultdict(list);rejected=set();exact={r['sha256']:i for i,r in enumerate(candidates)}
    for i,h in enumerate(hs):
        for j,b in enumerate(signature(h)):buckets[j,b].append(i)
    def hits(h):
        cand={i for j,b in enumerate(signature(h)) for i in buckets.get((j,b),[])}
        for i in cand-rejected:
            g=hs[i]
            if min(len(g),len(h))<128 and min(len(g),len(h))<.85*max(len(g),len(h)):continue
            inter=len(np.intersect1d(g,h,assume_unique=True))
            if inter/(len(g)+len(h)-inter)>=.85 or min(len(g),len(h))>=128 and inter/min(len(g),len(h))>=.95:yield i
    def reject(text):
        if not text:return
        rejected.update(hits(shingles(norm(text))))
    for filename in ['cail.jsonl','cases_unsplit.jsonl','other_unsplit.jsonl']:
        for r in records(W/'processed'/filename):reject(r['text'])
        print(filename,len(rejected),flush=True)
    for r in records(W/'splits/benchmark_test_inputs.jsonl'):reject(r['question'])
    for r in records(W/'splits/stard_development.jsonl'):reject(r['question'])
    with zipfile.ZipFile(W/'raw/LawBench/release.zip') as z:
        for f in z.namelist():
            if '/data/zero_shot/' in f and f.endswith('.json'):
                for r in json.loads(z.read(f)):reject(r['question'])
    overlapping=len(rejected);keep=[]
    for i,r in enumerate(candidates):
        if i in rejected:continue
        keep.append(r);rejected.update(j for j in hits(hs[i]) if j>i)
        if len(keep)==50000:break
    out=W/'processed/extra_facts_cpt.jsonl';temp=out.with_suffix('.part')
    with temp.open('w') as f:
        for r in keep:
            r['split']='train';f.write(json.dumps(r,ensure_ascii=False)+'\n')
    temp.replace(out)
    (W/'manifests/extra_facts.json').write_text(json.dumps(dict(candidate_count=len(candidates),excluded_cross_source=overlapping,accepted=len(keep),sha256=digest(out),version='官方 first_stage/train 案情片段',training_branch='扩展 CPT'),ensure_ascii=False,indent=2))
if __name__=='__main__':main()
