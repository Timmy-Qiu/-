"""Check original protocol, recovery and timed endpoints independently of the score sheets."""
from state import *
from tables import records
from cost import jobs
def check():
    log=jobs();runs=sorted(log,key=lambda j:j['start'])
    assert all(a['end']<=b['start'] for a,b in zip(runs,runs[1:]))
    for j in runs:
        stage=j['stage'];idx=1 if stage in ['long','E'] else 0 if stage in cfg['budgets'] else 2
        assert j['free_mib']>=cfg['min_mib'][j['scale']][idx]
    tests=read(W/'logs/tests.json');lock=read(W/'configs/lock.json')
    assert tests['signature']==lock['signature']==signature() and tests['status']=='DONE'
    assert digest(W/'src/tests.py')==tests['tests'] and digest(D/'visibility.json')==tests['visibility']
    assert lock['utc']<=min(j['start'] for j in runs if j['mode']=='formal')
    x=list(rows(root('smoke','0.8B',7)/'M/attempts.jsonl'))
    starts=[r for r in x if r['event']=='start'];saved=[r for r in x if r['event']=='saved']
    assert len(starts)==2 and starts[0]['pid']!=starts[1]['pid'] and starts[0]['run']==starts[1]['run']
    assert starts[1]['used']==saved[0]['used']>0 and [r['step'] for r in saved]==[1,2]
    probe=read(root('smoke','27B',7)/'long/result.json')
    assert probe['longest']==1939 and all(len(r['scores'])==4 for r in probe['groups'])
    assert len(probe['groups'])==4 and len({r['task'] for r in probe['groups']})==3
    assert digest(V/'configs/final_lock.json')==read(D/'audit.json')['v2_lock']
    prev=read(V/'configs/final_lock.json')
    assert digest(V/'configs/matrix.yaml')==prev['matrix_hash'] and digest(S/'locked_test_inputs.jsonl')==prev['input_hash']
    assert [r for r in rows(S/'locked_test_inputs.jsonl') if r['source'] in ['stard','CMMLU','unanswerable']]==list(rows(D/'core.jsonl'))
    chain_data=records('chains');stages=records('stages')
    by={(r['scale'],int(r['seed']),r['stage']):r for r in stages}
    for (s,seed,a),row in by.items():
        b=root('formal',s,seed);p=b/a;c=read(p/'complete.json')
        events=list(rows(p/'events.jsonl'));used=0.;hist=[]
        for e in events:
            assert predictive_limit(used,c['budget'],hist)
            hist.append(e['seconds']);used+=e['seconds']
            assert used<=c['budget']
        step=p/'stop.json'
        if step.exists():
            blocked=read(step)['discarded']
            assert blocked['step']==len(events)+1 and used+blocked['seconds']>c['budget'] and predictive_limit(used,c['budget'],hist)
        else:assert not predictive_limit(used,c['budget'],hist)
        assert len(events)==c['step'] and used==c['used']==float(row['effective_s'])
    for x in chain_data:
        s=x['scale'];seed=int(x['seed']);route=x['route']
        group=[by[s,seed,a] for a in {'C':['M','C'],'D':['P','D'],'E':['M','E']}.get(route,[route])]
        for k in ('effective_s','budget_s','wall_s','targets','inputs','generated','samples','cpt_targets','sft_labels','discarded_s'):
            assert abs(float(x[k])-sum(float(r[k]) for r in group))<1e-7
        assert x['within_2pct']==str(abs(float(x['effective_s'])/float(x['budget_s'])-1)<=.02)
    main=[x for x in chain_data if x['seed']=='7' and x['route'] in ('C','D','E')]
    assert len(main)==9 and len({(x['scale'],x['route']) for x in main})==9
    return dict(smoke_resume='DONE',signature_hash=digest(W/'configs/lock.json'),long_probe='DONE',original_matrix='unchanged',gpu_jobs_checked=len(log),sequential_jobs=True,whole_step_endpoints=len(by),main_chains=len(main),max_main_deviation_pct=max(abs(float(x['deviation_pct'])) for x in main),total_failed_job_s=sum(r['wall_s'] for r in log if r['status']=='FAILED'),discarded_updates_s=sum(float(r['discarded_s']) for r in stages))
if __name__=='__main__':print(check())
