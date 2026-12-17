"""Generate additional held-out evaluation IDs without accessing test labels."""
from common import *
def main():
    dev=[dict(id=r['id'],group_id=r['group_id'],source='cail',task='cail',question=r['messages'][1]['content']) for r in rows(S/'dev.jsonl') if r['source']=='cail']
    assert len(dev)==64
    excluded={r['group_id'] for r in rows(S/'locked_test_inputs.jsonl')}
    candidates=[r for r in rows(S/'test_inputs.jsonl') if r['source']=='cail' and r['group_id'] not in excluded]
    assert len(candidates)==31585
    candidates.sort(key=lambda r:sha('B11-V3-JSON-confirm-7/'+r['group_id']))
    hold=candidates[:100]
    assert len({r['group_id'] for r in hold+dev})==164
    groups={r['group_id'] for r in hold}
    for n in ['train_cpt','train_sft','train_grpo','dpo2k_with_cases','dev','rag_cases','locked_test_inputs']:
        assert not any(r['group_id'] in groups for r in rows(S/f'{n}.jsonl'))
    for n in ['test1','test2','test3']:
        for f in (W.parent/n/'results').rglob('*.json*'):
            if f.stat().st_size>100000000:continue
            text=f.read_text(errors='ignore')
            assert not any(r['id'] in text or r['question'] in text for r in hold)
    held=0
    for r in rows(S/'source_groups.jsonl'):
        if r['group_id'] in groups:
            assert r['source']=='cail' and r['official_split']=='test' and r['split']=='test';held+=1
    assert held==len(hold)
    checked=0
    for f in (V/'results').rglob('predictions.jsonl'):
        assert all(r.get('id') not in groups and r.get('group_id') not in groups for r in rows(f));checked+=1
    lines(D/'json_dev.jsonl',dev);lines(D/'json_confirm.jsonl',hold)
    save(D/'confirm.json',dict(pool=len(candidates),version='CAIL exercise_contest test',extra=held,historical_prediction_files=checked,selection='first 100 by SHA256(B11-V3-JSON-confirm-7/ + group_id)',hashes={p:digest(D/p) for p in ['json_dev.jsonl','cail.jsonl','json_confirm.jsonl']},scope='Exploratory. No observed project overlap. Unknown historical external use and pretraining exposure.'))
    print(read(D/'confirm.json'))
if __name__=='__main__':main()
