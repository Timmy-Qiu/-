from analysis import *
from state import cfg,signature
from blind import create
from cost import costs
def summary():
    inputs=list(rows(D/'core.jsonl'));keys=[x['id'] for x in inputs]
    vis=read(D/'visibility.json')
    history=[];table=[];errors=[];reviews={};ppl=[];dev=[];deltas=[];cross=[];gold=None
    for seed in (7,17,42):
        panels={};winners={}
        for s in scales:
            if seed!=7 and s!='4B':continue
            b=root('formal',s,seed)
            if not (b/'selection.json').exists():continue
            winner=select(b);winners[s]=winner
            z=read(b/'selection.json')
            dev.append(dict(scale=s,seed=seed,utc=z['utc'],n=z['decision']['n'],**z['decision']['hits'],winner=winner))
            panels[s]={};block={}
            for a in ('ABMCDEF' if seed==7 else 'CDE'):
                p=b/f'test-{a}'
                if not (p/'complete.json').exists():continue
                if gold is None:gold=gold_for(inputs)
                rr=checked(p,keys)
                actual='A' if a=='B' else winner if a=='F' else a
                h=endpoint(b,actual)[1];rag=a in 'BF'
                assert all(r['model_hash']==h and all(r.get(k if k!='n' else 'input_tokens')==v for k,v in vis[r['id']][int(rag)].items()) for r in rr)
                assert read(p/'complete.json')['utc']>z['utc']
                values,stats,err=score(inputs,rr,gold)
                assert stats['stard_n']==150 and stats['cmmlu_n']==300 and stats['refusal_n']==36
                block[a]=stats;panels[s][a]=values
                reviews[s,seed,a]=rr
                errors.append(dict(scale=s,seed=seed,method=a,**{k:err.get(k,0) for k in ['hit','abstain','extra_or_multiple','no_parseable_citation','wrong_law','wrong_article','wrong_granularity']}))
                table.append(dict(scale=s,seed=seed,method=a,adapter=actual,rag=rag,model_hash=h,**stats,cmmlu_change_vs_A_pp=stats['cmmlu_pct']-block['A']['cmmlu_pct'] if not rag and 'A' in block else None,manual='NOT_CONDUCTED'))
            for a in 'APMCDE':
                p=b/f'ppl-{a}'
                if not (p/'complete.json').exists():continue
                rr=checked(p)
                assert len(rr)==144 and read(p/'complete.json')['model_hash']==endpoint(b,a)[1]
                for src in sorted({r['source'] for r in rr}):
                    subset=[r for r in rr if r['source']==src];n=sum(r['targets'] for r in subset)
                    assert len(subset)==48
                    avg=sum(r['nll']*r['targets'] for r in subset)/n
                    ppl.append(dict(scale=s,seed=seed,stage=a,source=src,items=len(subset),targets=n,nll=avg,ppl=math.exp(avg)))
        if any(panels.values()):
            delta,did=contrasts(panels,winners,inputs,gold,history,seed)
            deltas.extend(dict(seed=seed,**r) for r in delta);cross.extend(dict(seed=seed,**r) for r in did)
    export('dev_selection',dev,['scale','seed','winner','C','D','E','n'])
    export('main',[r for r in table if r['seed']==7],['scale','method','stard_count','stard_n','cmmlu_count','cmmlu_n','refusal_count','refusal_n'])
    export('by_seed',table,['scale','seed','method','stard_count','stard_n'])
    export('paired',deltas,['scale','seed','contrast','metric','pp','lo95','hi95'])
    export('scale_differences',cross,['larger','smaller','seed','contrast','metric','pp','lo95','hi95'])
    export('errors',errors,['scale','seed','method','hit'])
    export('ppl',ppl,['scale','seed','stage','source','items','targets','ppl'])
    if len(table)>=21:
        export('outcome_counts',[dict(scale=r['scale'],seed=r['seed'],method=r['method'],metric=k[:-6],positive=v,negative=r[k[:-6]+'_n']-v) for r in table for k,v in r.items() if k.endswith('_count')])
        from aggregate import rebuild
        rebuild(T)
        from supplement import calculate
        reviews.update(calculate())
        from lawbench import evaluate
        evaluate()
    if len(reviews)==30:
        from sensitivity import compute
        compute(reviews,inputs,gold)
    create(reviews);costs()
    if history:
        from diagnostics import diagnostics
        diagnostics(reviews,inputs,gold)
        export('resample_counts',history)
        import recount
        recount.verify(T)
    return table,deltas
if __name__=='__main__':
    summary()
    for name in ['verify','render']:
        if (W/f'src/{name}.py').exists():__import__(name).main()
