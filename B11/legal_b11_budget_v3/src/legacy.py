from metrics import *
from tables import *
def analyze(rr,gold,first):
    pairs=collections.defaultdict(list);counts=collections.Counter()
    for r in rr:
        text=r['prediction'].strip()
        try:
            obj,end=json.JSONDecoder().raw_decode(text);tail=text[end:].strip()
            if isinstance(obj,dict):
                counts['trailing']+=bool(tail);counts['tail_cap']+=bool(tail) and r['output_tokens']==256
                counts['tail_input_truncated']+=bool(tail) and r.get('question_truncated',r.get('truncated',False))
                counts['tail_same_object']+=bool(tail) and text[:end] in tail
                counts['tail_extra_open_brace']+=bool(tail) and '{' in tail
                counts['tail_field_repeat']+=bool(tail) and any(x in tail for x in ['"articles"','"charges"','"penalty"'])
                if first:text=text[:end]
        except ValueError:pass
        values=measures(dict(r,prediction=text),gold[r['id']])
        for name,pair in values.items():pairs[name].append(pair)
    result=dict(mode='first_object_diagnostic' if first else 'strict',n=len(rr),**counts)
    for k,v in pairs.items():
        num,den=map(sum,zip(*v));result[k]=num/den if den else None;result[k+'_den']=den
    return result
def legacy():
    lock=read(V/'configs/final_lock.json')
    assert digest(S/'test_gold.jsonl')==lock['gold_hash']
    ids={r['id'] for r in rows(D/'cail.jsonl')};gold={r['id']:r for r in rows(S/'test_gold.jsonl') if r['id'] in ids}
    rr=[];proof=[]
    for a in ['sft','cpt_sft']:
        f,=(V/'results/test/test3'/a/'closed').glob('*/predictions.jsonl')
        assert read(f.parent/'complete.json')['sha256']==digest(f)
        panel=[r for r in rows(f) if r['source']=='cail']
        assert len(panel)==len(ids)==300 and {r['id'] for r in panel}==ids
        assert all(r['model_hash']==lock['model_hashes']['test3/'+a] for r in panel)
        for first in (False,True):
            rr.append(dict(protocol='V2 fixed data, 4B closed, 256 tokens',stage=a,**analyze(panel,gold,first)))
        proof.append(dict(stage=a,hash=digest(f),model=panel[0]['model_hash']))
    assert rr[2]['trailing']==rr[2]['tail_cap']==134
    export('historical_json',rr)
    save(D/'legacy_receipts.json',proof)
    for r in rr:print({k:v for k,v in r.items() if k in ['stage','mode','parsed_json','articles_micro_f1','charges_micro_f1','tail_cap','tail_same_object','tail_field_repeat','months_mae','months_mae_den']})
if __name__=='__main__':legacy()
