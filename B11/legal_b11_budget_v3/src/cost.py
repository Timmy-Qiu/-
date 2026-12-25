from state import *
from tables import *
import numpy as np
def jobs():
    by={};result=[]
    for r in rows(W/'logs/jobs.jsonl'):
        if 'job' not in r:continue
        if r['status']=='RUNNING':by[r['job']]=r;continue
        start=by[r['job']];mode,s,seed,a=Path(r['path']).relative_to(W).parts
        result.append(dict(job=r['job'],mode=mode,scale=s,seed=int(seed),stage=a,status=r['status'],gpu=r['gpu'],pid=r['pid'],start=start['utc'],end=r['utc'],wait_s=start['wait_s'],free_mib=start['card']['free'],wall_s=r['wall_s'],exit_code=r['exit_code'],planned_interrupt=r['planned_interrupt']))
    return result
def costs():
    ledger=jobs();export('gpu_jobs',ledger,['job','mode','scale','seed','stage','status','gpu','wall_s'])
    details=[];chains=[];sources=[];amount={}
    pool={r['id']:r['source'] for r in rows(S/'train_sft.jsonl')}
    data={}
    for r in rows(D/'mix.jsonl'):
        data[r['id']]=sum(v!=-100 for v in r['labels'])
    docs=list(rows(D/'docs.jsonl'))
    for p in sorted((W/'formal').glob('*/*/*/complete.json')):
        b=p.parent.parent;s=b.parent.name;seed=int(b.name);a=p.parent.name
        if a not in cfg['budgets']:continue
        c=check_complete(p.parent);ev=list(rows(p.parent/'events.jsonl'))
        ids_=[v for e in ev for v in e['ids']]
        used=sum(e['seconds'] for e in ev)
        assert abs(used-c['used'])<1e-6 and used<=c['budget']
        total=lambda k:sum(e.get(k,0) for e in ev)
        group=[g for e in ev for g in e.get('groups',[])]
        if a not in ['P','E']:
            for key in sorted(set(pool.values())):
                ix=[v for v in ids_ if pool[v]==key]
                n=sum(data[v] for v in ix)
                sources.append(dict(scale=s,seed=seed,stage=a,source=key,samples=len(ix),repeats=len(ix)-len(set(ix)),targets=n,target_pct=100*n/total('targets')))
        sunk=sum(j['wall_s'] for j in ledger if (j['mode'],j['scale'],j['seed'],j['stage'])==('formal',s,seed,a))
        stop=p.parent/'stop.json';discard=read(stop)['discarded']['seconds'] if stop.exists() else 0.
        mean=lambda k:float(np.mean([g[k] for g in group])) if group else None
        d=dict(scale=s,seed=seed,stage=a,run=c['run'],model_hash=c['sha256'],parent=read(p.parent/'parent.json')['parent'],steps=len(ev),effective_s=used,budget_s=c['budget'],shortfall_s=c['shortfall'],discarded_s=discard,wall_s=sunk,non_update_s=sunk-used-discard,inputs=total('inputs'),targets=total('targets'),generated=total('generated'),samples=len(ids_),unique_samples=len(set(ids_)),repeats=len(ids_)-len(set(ids_)),reward=mean('reward'),uniform=mean('uniform'),kl=mean('kl'),responses=len(group)*4,ref_tokens=total('reference_tokens'),ref_s=total('reference_seconds'),sampling_s=total('sampling_seconds'),peak_mib=max(e['peak_mib'] for e in ev),reserved_mib=max(e['reserved_mib'] for e in ev),input_tok_s=total('inputs')/used,target_tok_s=total('targets')/used,generated_tok_s=total('generated')/used,parameters=c['parameters'])
        trace=list(rows(p.parent/'attempts.jsonl'))
        committed=[u for u in trace if u['event']=='saved']
        failed=sum(j['wall_s'] for j in ledger if (j['mode'],j['scale'],j['seed'],j['stage'],j['status'])==('formal',s,seed,a,'FAILED'))
        assert len(committed)==len(ev) and all(x['step']==e['step'] and x['seconds']==e['seconds'] for x,e in zip(committed,ev))
        assert committed[-1]['sha256']==c['sha256']
        warm=sum(u.get('warmup_s',0) for u in trace)
        save_s=sum(u.get('save_s',0) for u in trace)
        d.update(warmup_s=warm,checkpoint_s=save_s,other_overhead_s=sunk-used-discard-warm-save_s,
                 attempts=sum(u['event']=='begin' for u in trace),failed_job_s=failed,
                 sft_labels=total('targets') if a not in ('P','E') else 0,cpt_targets=total('targets') if a=='P' else 0)
        if a=='P':
            d.update(unique_documents=sum(x['start']<total('inputs') for x in docs),unique_input_positions=min(total('inputs'),5000000),repeated_positions=max(0,total('inputs')-5000000))
        details.append(d);amount[s,seed,a]=d
    for s,seed in sorted({k[:2] for k in amount}):
        for a,route in [('M','M'),('C','MC'),('D','PD'),('E','ME'),('Mix',['Mix']),('X5',['X5']),('X74',['X74'])]:
            if not all((s,seed,k) in amount for k in route):continue
            chain=[amount[s,seed,k] for k in route]
            sums={x:sum(d[x] for d in chain) for x in ['effective_s','budget_s','wall_s','discarded_s','inputs','targets','generated','samples','cpt_targets','sft_labels','warmup_s','checkpoint_s','other_overhead_s','failed_job_s']}
            diff=sums['effective_s']-sums['budget_s']
            chains.append(dict(scale=s,seed=seed,route=a,**sums,deviation_s=diff,deviation_pct=100*diff/sums['budget_s'],within_2pct=abs(diff)<=.02*sums['budget_s'],peak_mib=max(d['peak_mib'] for d in chain)))
    export('stages',details,['scale','seed','stage','effective_s','wall_s','inputs','targets','generated','samples','peak_mib'])
    export('chains',chains,['scale','seed','route','effective_s','wall_s','deviation_pct','within_2pct'])
    export('sft_exposure',sources,['scale','seed','stage','source','samples','repeats','targets','target_pct'])
    return details,chains
if __name__=='__main__':costs()
