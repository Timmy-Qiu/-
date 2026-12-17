"""P2 measurements and their designated controls. Use only committed artifacts."""
from analysis import *
from state import cfg
EXTRAS=[('0.8B','X5'),('0.8B','X74'),('4B','Mix')]
def calculate():
    inp=list(rows(D/'core.jsonl'));keys=[r['id'] for r in inp];gold=gold_for(inp)
    dev=[r for r in rows(S/'stard_development.jsonl') if r['split']=='dev']
    history={r['last']:r for r in read(D/'history.json')}
    vis=read(D/'visibility.json')
    res=[];diff=[];ppl=[];data={};extra={}
    for s,a in [('0.8B','M'),('4B','C')]+EXTRAS:
        b=root('formal',s,7);p=b/('test-'+a)
        if not (p/'complete.json').exists():continue
        h=endpoint(b,a)[1];c=check_complete(b/a)
        rr=checked(p,keys)
        assert all(r['model_hash']==h and r['prompt_hash']==vis[r['id']][0]['prompt_hash'] for r in rr)
        values,stats,err=score(inp,rr,gold);data[a]=values
        old=history.get(read(b/a/'parent.json')['parent'])
        assert bool(old)==(a in ('X5','X74'))
        dev_hits=None
        if (b/('dev-'+a)/'complete.json').exists():
            dev_rr=checked(b/('dev-'+a),[r['id'] for r in dev])
            dev_hits=int(sum(measures(r,g)['strict_hit1'][0] for r,g in zip(dev_rr,dev)))
        res.append(dict(scale=s,method=a,sft_s=c['used']+c['offset'],prior_cpt_wall_h=old['cost']['gpu_hours'] if old else 0,prior_cpt_targets={'X5':4997558,'X74':74010588}.get(a,0),**stats,dev_hits=dev_hits,prior_cpt_steps=old['cost']['measured_updates'] if old else 0,prior_cpt_effective_h=old['cost']['update_hours'] if old else 0,model_hash=h))
        p=b/('ppl-'+a)
        if (p/'complete.json').exists():
            pr=checked(p)
            assert len(pr)==144 and all(r['model_hash']==h for r in pr)
            for k in sorted({r['source'] for r in pr}):
                rows_=[r for r in pr if r['source']==k];assert len(rows_)==48
                n=sum(r['targets'] for r in rows_)
                ppl.append(dict(scale=s,method=a,source=k,targets=n,ppl=math.exp(sum(r['targets']*r['nll'] for r in rows_)/n)))
        if (s,a) in EXTRAS:extra[s,7,a]=rr
    for s,a,z in [('0.8B','X5','M'),('0.8B','X74','M'),('0.8B','X74','X5'),('4B','Mix','C')]:
        if a not in data or z not in data:continue
        for k,x in data[a].items():
            y=data[z][k];v=np.array(x)-np.array(y)
            draws=bootstrap([v],design(inp,gold,k))
            l,h=np.quantile(draws,[.025,.975])
            diff.append(dict(scale=s,contrast=a+'-'+z,metric=k,n=len(v),left=sum(x),right=sum(y),pp=v.mean()*100,lo95=l,hi95=h))
    if extra:
        export('extension_results',res);export('extension_ppl',ppl);export('extension_paired',diff)
    return extra
