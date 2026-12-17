"""Separate missing evidence, unused retrieved evidence, and unverified or absent references."""
import collections,csv,json,sqlite3
from pathlib import Path
from pack import W
from laws import sha
from prepare import cite
from reward import citation,CIT
from unify import records
def main():
    word=json.loads((W/'manifests/bm25_word.json').read_text())['index_sha256']
    db=sqlite3.connect(f'file:{W}/indexes/laws_word_bm25.sqlite?mode=ro',uri=True)
    valid={c for name, in db.execute('SELECT DISTINCT name FROM docs') if (c:=citation(cite(name)))}
    dev={r['id']:r for r in records(W/'splits/stard_development.jsonl') if r['split']=='dev'}
    out=[]
    for p in sorted((W/'results/dev').glob('*/*/*/*/complete.json')):
        for r in records(p.parent/'predictions.jsonl'):
            if r['source']!='stard':continue
            q=dev[r['id']];g={c for v in q['gold'] if (c:=citation(cite(v)))}
            pred={c for m in CIT.finditer(r['prediction']) if (c:=citation(m[0]))}
            strict=citation(r['prediction']);picked=bool(strict and strict in g)
            seen=set()
            if r['condition']=='laws':
                cache=W/'cache/retrieval'/r['index_hash'][:16]/(sha('bm25-k3/v1/'+q['question'])+'.json')
                if cache.exists():
                    for h in json.loads(cache.read_text())['hits']:
                        if h['chunk_id'] in r['visible_evidence']:seen.add(citation(cite(h['name'])))
            reason='严格命中' if picked else '闭卷未命中' if r['condition']=='closed' else '已召回未严格采用' if seen&g else '可见证据未召回金标'
            out.append(dict(id=r['id'],scale=r['scale'],stage=r['stage'],condition=r['condition'],failure=reason,strict_hit=int(picked),valid_unmatched=len((pred-g)&valid),absent_from_snapshot=len(pred-valid),no_citation=int(not pred),refused=int(r['prediction'].strip('。')=='资料不足'),citation_count=len(pred),target_count=len(g),correct_refs=len(pred&g)))
    with (W/'results/dev_citation_audit.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=out[0].keys());w.writeheader();w.writerows(out)
if __name__=='__main__':main()
