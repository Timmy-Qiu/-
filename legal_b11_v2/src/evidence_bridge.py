"""Reconcile unique ranked articles, top chunks and references in visible context."""
import collections,csv,json
from pathlib import Path
from retrieval_eval import article
from eval_citation import refs,citation
from pack import W,digest
from prepare import cite
from laws import sha
from unify import records
from score import csvfile

def main():
    sel=json.loads((W/'results/retriever_selection.json').read_text())
    lock=json.loads((W/'configs/final_lock.json').read_text())
    assert digest(W/'results/retriever_selection.json')==lock['retriever_selection_hash']
    assert digest(W/'splits/test_gold.jsonl')==lock['gold_hash'] and digest(W/'splits/locked_test_inputs.jsonl')==lock['input_hash']
    gold={r['id']:r['gold'] for r in records(W/'splits/test_gold.jsonl') if r['id'].startswith('stard-')}
    evidence=list(csv.DictReader((W/'results/interim_evidence.csv').open()))
    rows=[]
    for c in ('laws','laws_cases'):
        stats={r['id']:r for r in records(W/f'results/retrieval_test_{c}.jsonl') if r['method']==sel['method']}
        x=collections.Counter()
        for r in records(W/'splits/locked_test_inputs.jsonl'):
            if r['source']!='stard':continue
            k=r['id'];g={article(a) for a in gold[k]}
            hits=json.loads((Path(sel['cache'][c])/(sha(r['question'])+'.json')).read_text())['hits'][sel['method']]
            assert [a['chunk_id'] for a in hits]==stats[k]['ranked_ids']
            names=[article(h['name']) for h in hits]
            d=bool(g&set(list(dict.fromkeys(names))[:sel['k']]))
            assert d==stats[k]['hit@3']
            h=bool(g&set(names[:sel['k']]))
            v=set();case=set()
            for hit in hits[:sel['k']]:
                found=refs(hit['name']+'\n'+hit['body'])
                if hit['name'].startswith('[案例]'):case.update(found)
                v.update(found)
                v.add(citation(cite(hit['name'])))
            target={citation(cite(a)) for a in gold[k]}-{None}
            e=bool(v & target)
            x.update(dict(n=1,unique_top3=d,chunk_headings=h,full_text=e,lost_to_duplicates=d and not h,additional_in_text=e and not h,additional_in_case=bool(case & target) and not h))
        assert x['n']==150
        panel=[int(a['visible_correct'])+int(a['visible_miss']) for a in evidence if a['source']=='stard' and a['condition']==c]
        assert panel and all(value==x['full_text'] for value in panel)
        rows.append(dict(corpus=c,**x))
    csvfile(W/'results/retrieval_visibility.csv',rows)
if __name__=='__main__':main()
