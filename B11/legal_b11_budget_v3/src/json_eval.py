"""Separate 4B CAIL evaluation. Never used to select a main model."""
from infer import *
from constraint import Constrain
from legacy import analyze
from tables import export
FILES={'dev':'json_dev.jsonl','orig':'cail.jsonl','extra':'json_confirm.jsonl'}
def digest_code():return {n:digest(W/'src'/n) for n in ('constraint.py','json_eval.py','infer.py','legacy.py','metrics.py')}
def names(part):
    return [f'json-{part}-{a}-{decode}' for a in 'CD' for decode in ['greedy','constrained']]
def get_inputs(part):
    file=FILES[part];assert read(D/'confirm.json')['hashes'][file]==digest(D/file)
    return list(rows(D/file))
def generate(task):
    _,part,a,dec=task.split('-');assert task in names(part)
    b=root('formal','4B',7);p=b/task;p.mkdir(exist_ok=True)
    if part!='dev':
        gate=read(b/'json_dev_gate.json')
        assert gate['code']==digest_code() and gate['pass'] and gate['data']==digest(D/'confirm.json')
    src,h=endpoint(b,a);items=get_inputs(part);keys=[r['id'] for r in items]
    info=dict(model_hash=h,task=task,code=digest_code(),data=digest(D/FILES[part]),max_new=256)
    run=sha(js(info));start=recover(p,keys,h,run)
    if (p/'complete.json').exists():return
    if (p/'meta.json').exists():assert read(p/'meta.json')==info
    else:save(p/'meta.json',info)
    seed_all(7);t,m=load('4B',src)
    eos=m.generation_config.eos_token_id
    stops={eos} if isinstance(eos,int) else set(eos)
    assert stops=={248044} and t.eos_token_id==248046
    stop=next(iter(stops))
    from transformers import LogitsProcessorList
    with torch.inference_mode():
        for r in items[start:]:
            x,v=prompt(t,r,[],256);z=tensor(x);g=Constrain(t,len(x),stop)
            before=sync();gen=m.generate(input_ids=z,attention_mask=torch.ones_like(z),max_new_tokens=256,do_sample=False,pad_token_id=t.pad_token_id,logits_processor=LogitsProcessorList([g] if dec=='constrained' else []))
            dt=sync()-before;new=gen[0,len(x):].tolist()
            row=dict(id=r['id'],source='cail',task='cail',group_id=r['group_id'],prediction=redact(t.decode(new,skip_special_tokens=True)).strip(),input_tokens=len(x),output_tokens=len(new),last_token=new[-1],im_end_count=new.count(t.eos_token_id),im_end_first=(new.index(t.eos_token_id)+1 if t.eos_token_id in new else None),eos=new[-1] in stops,forced_masks=g.masked,generation_seconds=dt,peak_mib=torch.cuda.max_memory_allocated()/2**20,run=run,model_hash=h,**v)
            row['checksum']=sha(js(row))
            with (p/'predictions.jsonl').open('a') as f:f.write(js(row)+'\n')
    assert recover(p,keys,h,run)==len(keys)
    save(p/'complete.json',dict(sha256=digest(p/'predictions.jsonl'),n=len(keys),run=run,model_hash=h,utc=now()))
def score_part(part):
    b=root('formal','4B',7);keys=[r['id'] for r in get_inputs(part)]
    if part=='dev':gold={r['id']:r for r in rows(S/'dev.jsonl') if r['source']=='cail'}
    else:
        assert digest(S/'test_gold.jsonl')==read(D/'audit.json')['gold']
        gold={r['id']:r for r in rows(S/'test_gold.jsonl') if r['id'] in keys}
    assert set(gold)==set(keys)
    result=[];hashes={}
    for task in names(part):
        _,_,a,dec=task.split('-');p=b/task
        assert read(p/'meta.json')['code']==digest_code()
        rr=checked(p,keys);hashes[task]=digest(p/'complete.json')
        assert all(r['model_hash']==endpoint(b,a)[1] for r in rr)
        for first in ([False,True] if dec=='greedy' else [False]):
            result.append(dict(split=part,stage=a,decode=dec,im_end=sum(bool(r['im_end_count']) for r in rr),multi_im_end=sum(r['im_end_count']>1 for r in rr),eos=sum(r['eos'] for r in rr),cap=sum(r['output_tokens']==256 for r in rr),masked_steps=sum(r['forced_masks'] for r in rr),gen_s=sum(r['generation_seconds'] for r in rr),**analyze(rr,gold,first)))
    export('json_'+part,result)
    if part=='dev':
        ok=all(r['parsed_json']>0 and r['trailing']==0 for r in result if r['decode']=='constrained')
        save(b/'json_dev_gate.json',{'code':digest_code(),'data':digest(D/'confirm.json'),'hashes':hashes,'pass':ok});assert ok
if __name__=='__main__':generate(sys.argv[1])
