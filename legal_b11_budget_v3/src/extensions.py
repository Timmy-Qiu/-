"""P1/P2 follow the committed primary panel. One lock is held across all new GPU jobs."""
from schedule import *
from analysis import score,gold_for
from tables import export
def check_primary():
    a=read(R/'acceptance.json')
    assert a['automated_P0']=='DONE' and a['core_predictions']==10206
    assert all((R/p).exists() for p in ['poster.pdf','poster.pptx','paper_en.pdf','report_zh.pdf','README.md'])
def summarize_extra():
    from metrics import checked
    core=list(rows(D/'core.jsonl'));gold=gold_for(core)
    out=[]
    for s,a in [('0.8B','M'),('0.8B','X5'),('0.8B','X74'),('4B','C'),('4B','Mix')]:
        b=root('formal',s,7);p=b/('test-'+a)
        if not (p/'complete.json').exists():continue
        rr=checked(p,[r['id'] for r in core]);_,stats,err=score(core,rr,gold)
        assert read(p/'complete.json')['model_hash']==endpoint(b,a)[1]
        c=check_complete(b/a)
        hist={r['last']:r for r in read(D/'history.json')}
        old=hist.get(read(b/a/'parent.json')['parent'])
        out.append(dict(scale=s,method=a,sft_s=c['used']+c['offset'],prior_cpt_wall_h=old['cost']['gpu_hours'] if old else 0,prior_cpt_targets={'X5':4997558,'X74':74010588}.get(a,0),**stats))
    export('extension_results',out)
def main(priority='all'):
    assert priority in ['P1','P2','all']
    claim();preflight();freeze();check_primary()
    state=W/'logs/extension_state.json'
    if priority!='P2':
        from json_eval import names,score_part
        for part in ['dev','orig','extra']:
            save(state,dict(priority='P1',stage='CAIL '+part,status='RUNNING'))
            for name in names(part):launch('formal','4B',7,name)
            score_part(part)
        for seed in [17,42]:
            save(state,dict(priority='P1',stage=f'seed {seed}',status='RUNNING'))
            for task in plan('formal','4B',seed):launch('formal','4B',seed,task)
            subprocess.run([sys.executable,'src/summarize.py'],check=True)
        save(state,dict(priority='P1',status='DONE'))
    if priority!='P1':
        for seed in [17,42]:
            for task in plan('formal','4B',seed):assert done(root('formal','4B',seed),task)
        assert (R/'tables/json_extra.csv').exists()
        for s,a in [('0.8B','X5'),('0.8B','X74'),('4B','Mix')]:
            save(state,dict(priority='P2',stage=a,status='RUNNING'))
            for task in [a,'dev-'+a,'test-'+a,'ppl-'+a]:launch('formal',s,7,task)
            summarize_extra()
            subprocess.run([sys.executable,'src/summarize.py'],check=True)
        save(state,dict(priority='P2',status='DONE'))
    refresh(dict(status='DONE',reason='扩展队列结束，请查验收文件'))
if __name__=='__main__':main(*sys.argv[1:])
