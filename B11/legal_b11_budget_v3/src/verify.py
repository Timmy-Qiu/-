from analysis import *
from state import *
from status import plan,done
def main():
    verify_data()
    lock=W/'configs/lock.json'
    if lock.exists():assert signature()==read(lock)['signature']
    inp=list(rows(D/'core.jsonl'));keys=[x['id'] for x in inp]
    assert len(set(keys))==len(keys)==486 and not set(keys)&{r['id'] for r in rows(D/'dev.jsonl')}
    assert not any(read(D/'audit.json')['intersections'].values())
    table={(r['scale'],r['method']):r for r in records('main')};checks={};issues=[];n=0;gold=None
    for s in scales:
        b=root('formal',s,7);completed=[];missing=[]
        for a in plan('formal',s,7):
            if not done(b,a):missing.append(a);continue
            completed.append(a)
            if a=='select':select(b);continue
            p=b/a;c=check_complete(p)
            if a in cfg['budgets']:
                meta=read(p/'parent.json')
                assert meta['signature']==signature() and meta['parent']==parent(b,a)[1] and meta['stage']==a and meta['scale']==s
                assert not meta['smoke'] and c['before']!=c['after']
                ev=list(rows(p/'events.jsonl'))
                assert [r['step'] for r in ev]==list(range(1,c['step']+1))
                assert all(math.isfinite(r['grad']) and math.isfinite(r['loss']) and r['seconds']>0 for r in ev)
                assert c['budget']==cfg['budgets'][a] and abs(sum(r['seconds'] for r in ev)-c['used'])<1e-6 and c['used']<=c['budget']
                if a=='E':
                    assert c['reference']==c['before']==read(b/'M/complete.json')['after']
                    assert all(len(r['groups'])==4 and all(len(x['scores'])==4 for x in r['groups']) for r in ev)
                if a=='C':
                    assert read(b/'M/complete.json')['used']==c['offset'] and c['before']==read(b/'M/complete.json')['after']
                if a in 'MCD':
                    ids_=[i for r in ev for i in r['ids']];start=read(b/'M/complete.json')['cursor'] if a=='C' else 0
                    order=[r['id'] for r in rows(D/'mix.jsonl')]
                    assert ids_==[order[(start+i)%len(order)] for i in range(len(ids_))] and c['cursor']==start+len(ids_)
            elif a.startswith('test-'):
                w=select(b);m=a[-1];real='A' if m=='B' else w if m=='F' else m
                assert read(p/'meta.json')['signature']==signature() and c['model_hash']==endpoint(b,real)[1]
                assert read(b/'selection.json')['utc']<c['utc']
                rr=checked(p,keys)
                if gold is None:gold=gold_for(inp)
                _,metrics,_=score(inp,rr,gold)
                for k,v in metrics.items():assert math.isclose(float(table[s,m][k]),v,abs_tol=1e-9)
                n+=len(rr)
            elif a.startswith('ppl-'):assert len(checked(p))==144
            else:assert len(checked(p))==64
        checks[s]=dict(done=completed,pending=missing)
    for r in records('chains'):
        if r['seed']=='7' and r['route'] in ('C','D','E','M') and r['within_2pct']!='True':issues.append([r['scale'],r['seed'],r['route'],'time outside tolerance'])
    if n==10206:
        assert len(table)==21 and len([r for r in records('paired') if r['primary']=='True' and r['seed']=='7'])==6
    status='FAILED' if issues else 'DONE' if not any(x['pending'] for x in checks.values()) and n==10206 else 'PENDING'
    audit=dict(utc=now(),automated_P0=status,protocol='DONE' if lock.exists() else 'PENDING',preflight='DONE',core_groups=n//486,core_predictions=n,required=10206,models=checks,issues=issues,human='NOT_CONDUCTED',P1='PENDING',P2='PENDING')
    if status=='DONE':
        from check_more import run_checks
        audit.update(run_checks())
        from proof import check
        audit['integrity']=check()
        from lawbench import evaluate
        nlaw=evaluate(True)
        audit.update(lawbench_predictions=nlaw,lawbench_status='DONE' if nlaw==3600 else 'PENDING')
        for r in records('chains'):
            if (r['seed']!='7' or r['route'] in ('X5','X74','Mix')) and r['within_2pct']!='True':
                audit['P1' if r['seed']!='7' else 'P2']='FAILED'
                issues.append([r['scale'],r['seed'],r['route'],'time outside tolerance'])
    latest=read(W/'review/latest.json')
    if (W/'review'/latest['folder']/'codex_decisions.json').exists():
        from fact_review import audit as fact_audit
        audit['model_review']=fact_audit()
        if (W/'review/抽查30_AI.csv').exists():
            from sensitivity import spot_check
            audit['ai_spotcheck']=spot_check(write=True)
    save(R/'acceptance.json',audit);print('P0',status,n)
if __name__=='__main__':main()
