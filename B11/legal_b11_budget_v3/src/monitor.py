"""Extension progress. Does not launch jobs or modify training artifacts."""
from status import *
import fcntl,statistics
def tasks():
    for part,n in [('dev',64),('orig',300),('extra',100)]:
        for a in 'CD':
            for m in ['greedy','constrained']:
                yield 'P1','4B',7,f'json-{part}-{a}-{m}',n
    for seed in (17,42):
        for a in plan('formal','4B',seed):
            yield 'P1','4B',seed,a,486 if a.startswith('test-') else 64 if a.startswith('dev-') else 0
    for s,k in [('0.8B','X5'),('0.8B','X74'),('4B','Mix')]:
        for a,n in [(k,0),('dev-'+k,64),('test-'+k,486),('ppl-'+k,144)]:
            yield 'P2',s,7,a,n
    if (W/'configs/lawbench.json').exists():
        for s in scales:
            for a in 'ACDE':yield 'P2',s,7,'law-'+a,300
def update():
    active=read(W/'logs/current.json');ledger=read(W/'ledger.json')
    data=[];rates=collections.defaultdict(list)
    jobs=list(rows(W/'logs/jobs.jsonl'))
    for j in jobs:
        if j.get('status')!='DONE':continue
        mode,s,seed,a=Path(j['path']).parts[-4:]
        if mode=='formal' and not a.startswith('json-'):
            rates[s,a.split('-')[0]].append(j['wall_s'])
    for pr,s,seed,a,size in tasks():
        b=root('formal',s,seed);p=b/a
        st='DONE' if done(b,a) else active['status'] if active.get('path')==str(p) else 'PENDING'
        n=used=estimate=0
        if a in cfg['budgets']:
            if (p/'last.json').exists():
                z=read(p/'last.json');n=z['step'];used=z['used']
            estimate=22+1.04*max(0,cfg['budgets'][a]-used)
        elif size:
            pred=p/'predictions.jsonl'
            items=[]
            if pred.exists():
                with pred.open('rb') as f:items=[json.loads(l) for l in f if l.endswith(b'\n')]
            n=len(items)
            if a.startswith('json-'):
                key=tuple(a.split('-')[-2:])
                if n>=5:rates[key]=[r['generation_seconds'] for r in items]
                rate=statistics.mean(rates[key] or [2.6 if key[1]=='greedy' else 2])
                estimate=22+max(0,size-n)*rate
            else:
                k=a.split('-')[0]
                rate=(statistics.median(rates[s,k] or [22+size*({'0.8B':1.2,'4B':1.1,'27B':1.85}[s] if k=='law' else .7)])-20)/size
                if n>=12:rate=statistics.mean(r['seconds' if k=='ppl' else 'generation_seconds'] for r in items)
                estimate=20+max(0,size-n)*max(0,rate)
        if st=='DONE':estimate=0
        data.append(dict(priority=pr,scale=s,seed=seed,task=a,status=st,n=n,expected=size,effective_s=used,remaining_gpu_s_estimate=estimate))
    totals={}
    for pr in ['P1','P2']:
        block=[r for r in data if r['priority']==pr]
        totals[pr]=dict(done=sum(r['status']=='DONE' for r in block),required=len(block),effective_h=sum(r['effective_s'] for r in block)/3600,remaining_gpu_h_estimate=sum(r['remaining_gpu_s_estimate'] for r in block)/3600)
    stat=dict(utc=now(),current=active,totals=totals,stages=data,heartbeat_age_s=time.time()-(W/'ledger.json').stat().st_mtime)
    save(W/'logs/extension_ledger.json',stat)
    intro=' · '.join(f"{pr} {t['done']}/{t['required']} 项，已提交训练 {t['effective_h']:.3f} h，预计剩余占卡 {t['remaining_gpu_h_estimate']:.2f} h" for pr,t in totals.items())
    if all(t['done']==t['required'] for t in totals.values()) and ledger['core_committed']==21:
        intro+=f"。P0 至 P2 合计有效训练 {ledger['effective_s']/3600+sum(t['effective_h'] for t in totals.values()):.3f} h。"
    md=['# P1 与 P2 扩展账本','UTC '+stat['utc']+'  ·  '+active['status']+'  ·  '+active.get('path',''),intro,'耗时按相同规模的完成作业中位数及当前推理速度估计，未含排队。训练仅统计已保存更新。完成回执须另经自动验收。','|优先级|模型|种子|阶段|状态|步数或预测数|有效秒|预计剩余分钟|\n|---|---|---|---|---|---:|---:|---:|']
    save(W/'EXTENSIONS.md','\n\n'.join(md)+'\n'+''.join(f"|{r['priority']}|{r['scale']}|{r['seed']}|{r['task']}|{r['status']}|{r['n']}|{r['effective_s']:.1f}|{r['remaining_gpu_s_estimate']/60:.1f}|\n" for r in data))
    f=W/'STATUS.md';x=f.read_text()
    if 'P1、P2 独立排期。' in x:
        save(f,x.replace('P1、P2 独立排期。',intro+' [扩展明细](EXTENSIONS.md)'))
    return stat
if __name__=='__main__':
    with (W/'logs/monitor.lock').open('a') as f:
        fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
        while True:
            st=update()
            if len(sys.argv)==1 or st['heartbeat_age_s']>1800 or st['current']['status']=='FAILED' or st['current'].get('reason','').startswith('扩展队列结束'):break
            time.sleep(15)
