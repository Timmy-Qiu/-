"""Compare two frozen statute indexes on the same 64 development questions."""
import collections,csv,json,math,sqlite3,time
import numpy as np
from laws import W
from retrieve import canonical,search
def main():
    manifest=json.loads((W/'manifests/bm25_word.json').read_text())
    old={r['id']:r for l in (W/'results/bm25_dev.jsonl').open() if (r:=json.loads(l))}
    db=sqlite3.connect(f'file:{W}/indexes/laws_word_bm25.sqlite?mode=ro',uri=True);rows=[]
    for line in (W/'splits/stard_development.jsonl').open():
        q=json.loads(line)
        if q['split']!='dev':continue
        t=time.perf_counter();hits=search(db,q['question'],50);elapsed=time.perf_counter()-t
        names=list(dict.fromkeys(canonical(h['name']) for h in hits));gold=set(map(canonical,q['gold']))
        row=dict(id=q['id'],group_id=q['group_id'],seconds=elapsed,gold_count=len(gold))
        for k in [1,3,5,10]:
            found=len(gold.intersection(names[:k]))
            row[f'hit@{k}']=int(found>0);row[f'recall@{k}']=found/len(gold)
        rows.append(row)
    assert len(rows)==len(old)==64
    metrics=[k for k in rows[0] if '@' in k];data=[]
    rng=np.random.default_rng(7)
    # One query per group. Stratify by number of relevant articles.
    assert len({r['group_id'] for r in rows})==len(rows)
    by=collections.defaultdict(list)
    for i,r in enumerate(rows):by[min(3,r['gold_count'])].append(i)
    samples=np.concatenate([rng.choice(idx,(10000,len(idx)),replace=True) for idx in by.values()],axis=1)
    for k in metrics:
        before=np.array([old[r['id']][k] for r in rows]);after=np.array([r[k] for r in rows]);diff=after-before
        low,high=np.quantile(diff[samples].mean(1),[.025,.975])
        data.append(dict(metric=k,n=len(rows),before=before.mean(),after=after.mean(),delta=diff.mean(),ci_low=low,ci_high=high))
    (W/'results/bm25_word_dev.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows))
    with (W/'results/word_paired_dev.csv').open('w') as f:
        writer=csv.DictWriter(f,fieldnames=data[0]);writer.writeheader();writer.writerows(data)
    (W/'results/word_dev_cost.json').write_text(json.dumps(dict(n=len(rows),p50=float(np.median([r['seconds'] for r in rows])),p95=float(np.quantile([r['seconds'] for r in rows],.95)),method='SQLite FTS5 BM25 top 50',index_hash=manifest['index_sha256']),indent=2))
if __name__=='__main__':main()
