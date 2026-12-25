"""Independent receipt and table checks, including fresh-process inference evidence."""
from analysis import *
from state import *
from status import done,plan
from supplement import EXTRAS
from legacy import analyze
from cost import jobs
from recount import verify as recount
def same(row,kw):
    for k,v in kw.items():
        if v is None:assert row[k]=='',k
        elif isinstance(v,str):assert row[k]==v,(k,v,row[k])
        else:assert math.isclose(float(row[k]),v,rel_tol=1e-10,abs_tol=1e-9),(k,v,row[k])
def json_runs():
    split={'dev':'json_dev.jsonl','orig':'cail.jsonl','extra':'json_confirm.jsonl'}
    b=root('formal','4B',7);confirmed=read(D/'confirm.json')
    hashes={n:digest(W/'src'/n) for n in ['constraint.py','json_eval.py','infer.py','legacy.py','metrics.py']}
    groups=set();totals={};audit=[]
    for part,name in split.items():
        assert digest(D/name)==confirmed['hashes'][name]
        inp=list(rows(D/name));keys=[r['id'] for r in inp]
        assert len(keys)==dict(dev=64,orig=300,extra=100)[part]
        for x in inp:
            assert not set(x)&{'answer','gold','label','evidence_ids'} and x['group_id'] not in groups
            groups.add(x['group_id'])
        result=T/f'json_{part}.csv'
        if not result.exists():continue
        if part=='dev':
            gate=read(b/'json_dev_gate.json')
            assert gate['pass'] and gate['data']==digest(D/'confirm.json') and gate['code']==hashes
        tab=records('json_'+part)
        assert len(tab)==6
        gold={r['id']:r for r in rows(S/('dev.jsonl' if part=='dev' else 'test_gold.jsonl')) if r['id'] in keys}
        assert len(gold)==len(keys)
        prompts=None;total=0
        for a in 'CD':
            for decoder in ['greedy','constrained']:
                task=f'json-{part}-{a}-{decoder}';p=b/task
                if part=='dev':assert gate['hashes'][task]==digest(p/'complete.json')
                c=check_complete(p);meta=read(p/'meta.json')
                assert meta==dict(model_hash=endpoint(b,a)[1],task=task,code=hashes,data=digest(D/name),max_new=256)
                assert c['run']==sha(js(meta)) and c['model_hash']==meta['model_hash']
                rr=checked(p,keys);total+=len(rr)
                ph=[r['prompt_hash'] for r in rr]
                if prompts is None:prompts=ph
                assert ph==prompts
                assert all(0<r['output_tokens']<=256 and not r['visible'] and (r['last_token']==248044)==r['eos'] for r in rr)
                for first in ([False,True] if decoder=='greedy' else [False]):
                    values=analyze(rr,gold,first)
                    row,=[r for r in tab if (r['stage'],r['decode'],r['mode'])==(a,decoder,values['mode'])]
                    same(row,values)
                    same(row,dict(im_end=sum(bool(r['im_end_count']) for r in rr),multi_im_end=sum(r['im_end_count']>1 for r in rr),eos=sum(r['eos'] for r in rr),cap=sum(r['output_tokens']==256 for r in rr)))
                if decoder=='greedy':greedy=rr
                obj=collections.Counter(same_as_greedy=sum(r['prediction']==g['prediction'] for r,g in zip(rr,greedy)),open_object_at_cap=0,unclosed_articles=0,unclosed_charges=0)
                for r in rr:
                    try:q,_=json.JSONDecoder().raw_decode(r['prediction'].strip())
                    except ValueError:
                        q={}
                        if r['output_tokens']==256:
                            obj['open_object_at_cap']+=1
                            obj['unclosed_articles']+=int(']' not in r['prediction'])
                            obj['unclosed_charges']+=int(']' in r['prediction'] and r['prediction'].count('[')>r['prediction'].count(']'))
                    if not isinstance(q,dict):q={}
                    for k,typ in [('articles',int),('charges',str)]:
                        x=q.get(k)
                        obj[k+'_absent_or_empty']+=int(not isinstance(x,list) or not x)
                        obj[k+'_bad_entry']+=int(isinstance(x,list) and any(type(v)!=typ for v in x))
                audit.append(dict(split=part,stage=a,decode=decoder,n=len(rr),p50_s=np.median([r['generation_seconds'] for r in rr]),p95_s=np.quantile([r['generation_seconds'] for r in rr],.95),output_tokens=sum(r['output_tokens'] for r in rr),input_tokens=sum(r['input_tokens'] for r in rr),peak_mib=max(r['peak_mib'] for r in rr),after_im_end=sum(r['im_end_first'] is not None and r['im_end_first']<r['output_tokens'] for r in rr),**obj))
        totals[part]=total
    if audit:export('json_diagnostics',audit)
    return totals
def run_checks():
    inp=list(rows(D/'core.jsonl'));keys=[x['id'] for x in inp];gold=gold_for(inp)
    dev=[r['id'] for r in rows(D/'dev.jsonl')];ppl=[sha(k) for v in read(D/'ppl.json').values() for k,x in v]
    by={(x['scale'],int(x['seed']),x['method']):x for x in records('by_seed')}
    if (T/'extension_results.csv').exists():
        by.update({(x['scale'],7,x['method']):x for x in records('extension_results') if (x['scale'],x['method']) in EXTRAS})
    stage={(r['scale'],int(r['seed']),r['stage']):r for r in records('stages')}
    order=[r['id'] for r in rows(D/'mix.jsonl')]
    stard={r['id'] for r in rows(S/'train_sft.jsonl') if r['source']=='stard'}
    extra=[i for i in order if i in stard]*7
    mix=[]
    for j,i in enumerate(order):
        mix.append(i);mix.extend(extra[j*len(extra)//len(order):(j+1)*len(extra)//len(order)])
    assert len(mix)==len(order)+7*436
    pool={'Mix':mix,'E':[r['id'] for r in rows(D/'train_grpo.jsonl')],'P':['pack-'+str(i) for i in range(2442)]}
    events={(j['scale'],j['seed'],j['stage']):j for j in jobs() if j['mode']=='formal' and j['status']=='DONE'}
    reloads={};counts={};sig=signature()
    valid=[]
    for s,seed,tag,ts in [(s,7,'P0',plan('formal',s,7)) for s in scales]+[('4B',seed,'seed'+str(seed),plan('formal','4B',seed)) for seed in [17,42]]+[(s,7,a,[a,'dev-'+a,'test-'+a,'ppl-'+a]) for s,a in EXTRAS]:
        b=root('formal',s,seed)
        if not all(done(b,t) for t in ts):continue
        w=select(b);n=0
        for t in ts:
            if t=='select':continue
            p=b/t;c=check_complete(p)
            if t in cfg['budgets']:
                z=read(p/'parent.json')
                assert z['signature']==sig and z['run']==c['run']==sha(js({k:v for k,v in z.items() if k!='run'}))
                assert z['parent']==parent(b,t)[1] and (s,seed,t,False)==(z['scale'],z['seed'],z['stage'],z['smoke'])
                assert z['budget']==c['budget']==cfg['budgets'][t] and c['used']<=c['budget'] and c['before']!=c['after']
                start=0
                if t in ('C','E'):
                    m=read(b/'M/complete.json');assert c['before']==m['after']
                    if t=='E':assert c['reference']==m['after']
                    else:start=m['cursor'];assert c['offset']==m['used']
                rr=list(rows(p/'events.jsonl'));seq=pool.get(t,order);seen=[i for r in rr for i in r['ids']]
                assert seen==[seq[j%len(seq)] for j in range(start,start+len(seen))]
                assert len(seen)==len(rr)*(4 if t=='E' else 16) and c['cursor']==start+len(seen)
                assert all(math.isfinite(r['loss']) and math.isfinite(r['grad']) and r['seconds']>0 and r['step']==j for j,r in enumerate(rr,1))
                if t=='E':
                    for r in rr:
                        assert len(r['groups'])==4 and all(len(g['scores'])==4 for g in r['groups'])
                        assert sum(sum(g['lengths']) for g in r['groups'])==r['generated']
                assert abs(c['used']-sum(r['seconds'] for r in rr))<1e-6
                same(stage[s,seed,t],dict(samples=len(seen),effective_s=c['used'],steps=len(rr),model_hash=c['sha256'],**{k:sum(r[k] for r in rr) for k in ['inputs','targets','generated']}))
                continue
            kind,a=t.split('-')
            actual='A' if a=='B' else w if a=='F' else a
            check={'test':keys,'dev':dev,'ppl':ppl}[kind];rr=checked(p,check)
            meta=dict(task=t,model_hash=endpoint(b,actual)[1],signature=sig,ids=sha(js(check)),smoke=False,scale=s,seed=b.name)
            assert meta==read(p/'meta.json') and sha(js(meta))==c['run'] and c['model_hash']==meta['model_hash']
            if kind=='test':
                assert read(b/'selection.json')['utc']<c['utc']
                _,stats,_=score(inp,rr,gold);same(by[s,seed,a],stats);n+=len(rr)
                if actual!='A':
                    trainer=events[s,seed,actual];tester=events[s,seed,t]
                    assert tester['pid']!=trainer['pid'] and tester['start']>trainer['end']
                    assert all(r['output_tokens']>0 for r in rr)
                    reloads[s]=reloads.get(s,0)+1
            if kind=='ppl':
                for src in {r['source'] for r in rr}:
                    subset=[r for r in rr if r['source']==src]
                    nll=sum(r['nll']*r['targets'] for r in subset);m=sum(r['targets'] for r in subset)
                    x,=[x for x in records('extension_ppl' if (s,a) in EXTRAS else 'ppl') if x['scale']==s and x.get('stage',x.get('method'))==a and x['source']==src]
                    same(x,dict(targets=m,ppl=math.exp(nll/m)))
        counts[tag]=counts.get(tag,0)+n
        valid.append(tag)
    nc=recount(T);json_counts=json_runs()
    assert counts['P0']==10206 and set(reloads)==set(scales)
    p1=all(counts.get('seed'+str(seed))==1458 for seed in [17,42]) and json_counts=={'dev':256,'orig':1200,'extra':400}
    p2=all(counts.get(a)==486 for s,a in EXTRAS)
    review=read(W/'review/latest.json')
    assert review['total']==sum(counts.values())//486*36
    return dict(P1='DONE' if p1 else 'PENDING',P2='DONE' if p2 else 'PENDING',test_predictions=counts,json_predictions=json_counts,verified_fresh_adapter_generation_jobs=reloads,reconstructed_contrasts=nc,blind_unique=review['unique'],blind_total=review['total'])
