"""Exploratory transfer, closed book. Frozen primary artifacts remain read-only."""
from state import *
from analysis import bootstrap,checked,measures,gold_for
from tables import export,records,T
import numpy as np
SPEC=W/'configs/lawbench.json'
ITEMS=D/'lawbench.jsonl'
TASKS=('1-2','2-4','2-8','3-6')
ARM='ACDE'
def register():
    src=S/'locked_test_inputs.jsonl';v2=read(V/'configs/final_lock.json')
    assert digest(src)==v2['input_hash'] and digest(V/'configs/final_lock.json')==read(D/'audit.json')['v2_lock']
    qs=[r for r in rows(src) if r['source']=='LawBench']
    assert collections.Counter(r['task'] for r in qs)==dict.fromkeys(TASKS,75)
    assert all(set(x)=={'id','task','group_id','source','question'} for x in qs)
    assert all(len({r[k] for r in qs})==300 for k in ('id','group_id','question'))
    group={r['group_id'] for r in qs}
    for fn in ['train_sft','train_grpo','dpo2k_with_cases','train_cpt','rag_cases','dev','stard_development']:
        assert all(r['group_id'] not in group for r in rows(S/(fn+'.jsonl')))
    if ITEMS.exists():assert list(rows(ITEMS))==qs
    else:lines(ITEMS,qs)
    spec=dict(scale=list(scales),seed=7,methods=ARM,groups=list(TASKS),split=digest(ITEMS),max_new=96,rag=False,
              primary_lock=digest(W/'configs/lock.json'),script=digest(Path(__file__)),base_code=signature(),
              analysis='Exploratory follow-up after P1. No new selection. V2 matching unique option or subject. All 4 tasks, 75 each. Paired differences C-A, D-C, E-C, 10000 bootstrap draws by task, seed 7, unadjusted.',
              use='All A/C/D/E official endpoints. No training, closed, greedy, identical prompts. Prior V2 evaluation may have been seen.')
    if SPEC.exists():assert read(SPEC)['design']==spec
    else:save(SPEC,dict(utc=now(),design=spec))
    print('LawBench',len(qs),digest(SPEC))
def inputs():
    spec=read(SPEC)['design']
    assert spec['script']==digest(Path(__file__)) and spec['base_code']==signature() and spec['split']==digest(ITEMS)
    return list(rows(ITEMS))
def meta(s,a):
    return dict(model_hash=endpoint(root('formal',s,7),a)[1],scale=s,seed=7,method=a,design=digest(SPEC))
def generate(s,a):
    from infer import seed_all,load,recover,tensor,ids,torch,prompt,sync
    assert a in list(ARM) and s in scales
    items=inputs();keys=[r['id'] for r in items]
    b=root('formal',s,7);p=b/('law-'+a);p.mkdir(exist_ok=True)
    src,h=endpoint(b,a);info=meta(s,a);run=sha(js(info))
    if (p/'meta.json').exists():assert read(p/'meta.json')==info
    else:save(p/'meta.json',info)
    start=recover(p,keys,h,run)
    if (p/'complete.json').exists():return
    seed_all(7);t,m=load(s,src)
    with torch.inference_mode():
        z=tensor(ids(t,'法律条文'))
        m.generate(input_ids=z,attention_mask=torch.ones_like(z),do_sample=False,max_new_tokens=1,pad_token_id=t.pad_token_id)
        for r in items[start:]:
            x,v=prompt(t,r,[],96);assert not v['truncated'] and not v['visible']
            z=tensor(x);before=sync()
            y=m.generate(input_ids=z,attention_mask=torch.ones_like(z),do_sample=False,max_new_tokens=96,pad_token_id=t.pad_token_id)
            dt=sync()-before;new=y[0,len(x):].tolist()
            row=dict(id=r['id'],source='LawBench',task=r['task'],group_id=r['group_id'],prediction=redact(t.decode(new,skip_special_tokens=True)).strip(),input_tokens=len(x),output_tokens=len(new),generation_seconds=dt,peak_mib=torch.cuda.max_memory_allocated()/2**20,run=run,model_hash=h,**v)
            row['checksum']=sha(js(row))
            with (p/'predictions.jsonl').open('a') as f:f.write(js(row)+'\n')
    assert recover(p,keys,h,run)==len(keys)
    save(p/'complete.json',dict(sha256=digest(p/'predictions.jsonl'),n=len(keys),run=run,model_hash=h,utc=now()))
    checked(p,keys)
def evaluate(check=False):
    if not SPEC.exists():return 0
    blocks=[];effects=[];prompts=None;count=0
    for s in scales:
        b=root('formal',s,7)
        if not all((b/('law-'+a)/'complete.json').exists() for a in ARM):continue
        inp=inputs();gold=gold_for(inp);key=[r['id'] for r in inp]
        strata=[[i for i,r in enumerate(inp) if r['task']==k] for k in TASKS]
        hit={}
        for a in ARM:
            p=b/('law-'+a);c=check_complete(p);m=meta(s,a)
            assert c['run']==sha(js(m)) and c['model_hash']==m['model_hash'] and m==read(p/'meta.json')
            assert c['utc']>read(SPEC)['utc']>read(b/'selection.json')['utc']
            rr=checked(p,key);count+=len(rr)
            ph=[r['prompt_hash'] for r in rr]
            if prompts is None:prompts=ph
            assert ph==prompts and all(not r['visible'] and not r['truncated'] and all(r[k]==g[k] for k in ['task','source','group_id']) for r,g in zip(rr,inp))
            scores=[measures(r,gold[r['id']]) for r in rr]
            hit[a]=np.array([r['official_accuracy'][0] for r in scores])
            for task,ix in zip((*TASKS,'all'),[*strata,list(range(300))]):
                times=[rr[j]['generation_seconds'] for j in ix];n=len(ix);wins=int(sum(hit[a][ix]))
                blocks.append(dict(scale=s,seed=7,method=a,task=task,correct=wins,n=n,pct=100*wins/n,
                    no_option=int(sum(scores[j]['official_abstention'][0] for j in ix)),input_tokens=sum(rr[j]['input_tokens'] for j in ix),
                    output_tokens=sum(rr[j]['output_tokens'] for j in ix),cap=sum(rr[j]['output_tokens']==96 for j in ix),gen_s=sum(times),
                    p50_s=np.median(times),p95_s=np.quantile(times,.95),peak_mib=max(rr[j]['peak_mib'] for j in ix),model_hash=m['model_hash']))
        for a,z in [('C','A'),('D','C'),('E','C')]:
            diff=hit[a]-hit[z];lo,hi=np.quantile(bootstrap([diff],strata),[.025,.975])
            effects.append(dict(scale=s,contrast=a+'-'+z,left=int(sum(hit[a])),right=int(sum(hit[z])),n=len(diff),pp=100*diff.mean(),lo95=lo,hi95=hi))
    if count:
        for name,tab in [('lawbench',blocks),('lawbench_paired',effects)]:
            if check:assert records(name)==[{k:str(v) for k,v in r.items()} for r in tab]
            else:export(name,tab)
    return count
def queue():
    from schedule import claim,preflight,freeze,launch,refresh
    claim();preflight();freeze()
    assert all(read(R/'acceptance.json')[k]=='DONE' for k in ('P1','P2','automated_P0'))
    register()
    for s in scales:
        for a in ARM:launch('formal',s,7,'law-'+a)
        evaluate()
    assert evaluate(True)==3600
    refresh(dict(status='DONE',reason='扩展队列结束，LawBench 数据核验通过'))
if __name__=='__main__':
    op,*args=sys.argv[1:]
    if op=='register':register()
    elif op=='queue':queue()
    elif op=='generate':generate(*args)
    else:raise ValueError(op)
