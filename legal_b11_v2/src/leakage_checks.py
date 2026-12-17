"""Independent lineage and index-content checks on frozen inputs."""
import collections,hashlib,json,sqlite3
from laws import W,sha
from unify import records
from pack import digest
def main():
    files={f:list(records(W/f'splits/{f}.jsonl')) for f in ['train_sft','train_grpo','dpo2k_with_cases','rag_cases','test_inputs','dev','fixed_stard_train']}
    keys=lambda pool:{r['group_id'] for r in pool}
    held=keys(files['test_inputs'])|keys(files['dev'])
    derived=[keys(files[f]) for f in ['train_sft','train_grpo','dpo2k_with_cases']]
    for i,groups in enumerate(derived):
        assert not groups&held
        assert all(not (groups&o) for o in derived[:i])
    for f in ['train_sft','train_grpo','dpo2k_with_cases','fixed_stard_train']:
        assert all(r['source'] not in ('LawBench','CMMLU') and r.get('parent_ids') for r in files[f])
    cases={r['id']:r for r in files['rag_cases']};assert keys(files['rag_cases']).isdisjoint(held)
    db=sqlite3.connect(f'file:{W}/indexes/laws_cases_bm25.sqlite?mode=ro',uri=True)
    seen=set()
    for sid,body in db.execute("SELECT source_id,body FROM docs WHERE name LIKE '[案例]%'"):
        assert sid in cases and body in cases[sid]['text']
        assert not any(k in cases[sid] for k in ['gold','answer','question','labels'])
        seen.add(sid)
    assert seen==set(cases)
    # Verify every fixed choice contains exactly one accepted article and two distinct distractors.
    for r in files['fixed_stard_train']:
        assert len(set(r['choices']))==3 and len(set(r['choices'])&set(r['gold']))==1
    for f in ['test_inputs','dev','train_sft','train_grpo','dpo2k_with_cases']:
        ids=[r['id'] for r in files[f]];assert len(ids)==len(set(ids))
    assert all('gold' not in r and 'answer' not in r for r in files['test_inputs'])
    by_source=collections.Counter(r['source'] for r in files['test_inputs'])
    out=dict(cross_stage_group_overlap=0,heldout_group_overlap=0,indexed_cases=len(seen),individually_checked_index=True,source_counts=by_source,preference_sha256=digest(W/'splits/dpo2k_with_cases.jsonl'),status='DONE')
    (W/'manifests/lineage_index_audit.json').write_text(json.dumps(out,indent=2,ensure_ascii=False))
if __name__=='__main__':main()
