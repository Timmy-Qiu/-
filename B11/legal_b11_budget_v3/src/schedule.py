from status import *
import fcntl,uuid,traceback,shutil
from metrics import select
J=W/'logs/jobs.jsonl'
lock=None
def claim():
    global lock
    lock=(W/'logs/queue.lock').open('a')
    try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    except BlockingIOError:raise SystemExit('已有 V3 调度器或单卡作业持锁')
def required(s,task):
    return cfg['min_mib'][s][1 if task in ['E','long'] else 0 if task in cfg['budgets'] else 2]
def gate(path):
    minimum=required(path.parents[1].name,path.name)
    since=time.monotonic()
    while True:
        gpu=cards()
        for r in sorted(gpu,key=lambda r:(r['load'],-r['free'])):
            if r['free']<minimum or r['name']!='NVIDIA RTX 6000D':continue
            u=r['uuid'];held=[]
            try:
                for typ in ('card','secondary'):
                    f=V/f'logs/{typ}-{u}.lock'
                    if typ=='secondary' and not f.exists():continue
                    fd=f.open('r') if f.exists() else f.open('a')
                    held.append(fd);fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
                check=next(c for c in cards() if c['uuid']==u)
                if check['free']>=minimum:return held,check,time.monotonic()-since
            except BlockingIOError:pass
            for fd in held:fd.close()
        info=dict(path=str(path),status='BLOCKED',reason=f'等待空闲显存至少 {minimum} MiB 且能持有 UUID 锁的卡',pid=os.getpid(),wait_s=time.monotonic()-since)
        journal(J,**info,cards=gpu);refresh(info,gpu)
        for i in range(5):time.sleep(60);refresh()
def launch(mode,s,seed,task):
    b=root(mode,s,seed);p=b/task
    if task=='select':select(b);return
    if done(b,task):check_complete(p);return
    cmd=[sys.executable,'-u',str(W/'src/worker.py'),mode,s,str(seed),task]
    if task.startswith('law-'):
        assert mode=='formal' and seed==7 and task in ['law-'+a for a in 'ACDE']
        cmd=[sys.executable,'-u',str(W/'src/lawbench.py'),'generate',s,task[-1]]
    if task.startswith('json-'):
        assert mode=='formal' and s=='4B' and seed==7
        cmd=[sys.executable,'-u',str(W/'src/json_eval.py'),task]
    if task=='long':
        assert mode=='smoke' and s=='27B'
        cmd=[sys.executable,'-u',str(W/'src/long_probe.py')]
        if (p/'result.json').exists():
            result=read(p/'result.json')
            assert result['parent']==endpoint(b,'M')[1] and result['net']==digest(W/'src/net.py') and result['code']==digest(W/'src/long_probe.py')
            return
    for attempt in range(2):
        held,r,wait=gate(p);t=time.monotonic();uid=uuid.uuid4().hex;u=r['uuid']
        log=W/f'logs/{mode}-{s}-{seed}-{task}-{uid}.log'
        try:
            with log.open('w') as f:
                child=subprocess.Popen(cmd,stdout=f,stderr=subprocess.STDOUT,env=dict(os.environ,CUDA_VISIBLE_DEVICES=u,B11V3_JOB=uid,B11V3_FREE=str(r["free"])),pass_fds=tuple(x.fileno() for x in held+[lock]))
                info=dict(path=str(p),status='RUNNING',job=uid,pid=child.pid,gpu=u,log=str(log))
                journal(J,**info,cmd=cmd,card=r,wait_s=wait)
                while True:
                    try:refresh(info,cards())
                    except Exception:traceback.print_exc()
                    try:rc=child.wait(timeout=45);break
                    except subprocess.TimeoutExpired:continue
        finally:
            for fd in held:fd.close()
        interrupted=rc==75 and mode=='smoke' and task=='M' and s=='0.8B' and attempt==0
        info.update(status='DONE' if rc==0 else 'PENDING' if interrupted else 'FAILED',exit_code=rc,wall_s=time.monotonic()-t,planned_interrupt=interrupted)
        journal(J,**info);refresh(info)
        if not rc:
            if task=='long':
                assert read(p/'result.json')['longest']==1939
            else:check_complete(p)
            return
        if not interrupted:raise RuntimeError(f'GPU job failed, see {log}')
    raise RuntimeError('retry limit')
def validate_tests():
    r=read(W/'logs/tests.json')
    assert r['status']=='DONE' and r['signature']==signature() and digest(W/'src/tests.py')==r['tests']
    assert digest(D/'visibility.json')==r['visibility']
def freeze():
    validate_tests();verify_data()
    launch('smoke','27B',7,'long')
    probe=read(root('smoke','27B',7)/'long/result.json')
    assert len(probe['groups'])==4 and len({r['task'] for r in probe['groups']})==3
    assert all(len(g['scores'])==4 for g in probe['groups'])
    for s in scales:
        b=root('smoke',s,7)
        for a in plan('smoke',s,7):
            if a=='select':select(b);continue
            c=check_complete(b/a)
            if a in cfg['budgets']:
                signed=read(b/a/'parent.json')['signature']
                if signed!=signature():
                    prior=W/'archive/smoke_pre_gc'
                    assert s!='27B' or a=='M'
                    assert signed==read(prior/'tests.json')['signature']
                    assert signed['code']['net.py']==digest(prior/'net.py')
                    signed['code']['net.py']=digest(W/'src/net.py')
                    assert signed==signature()
                assert c['before']!=c['after']
            if a=='E':
                assert c['reference']==c['before']
                assert all(len(ev['groups'])==4 and all(len(g['scores'])==4 for g in ev['groups']) for ev in rows(b/a/'events.jsonl'))
        assert next(rows(b/'M/events.jsonl'))['inputs']==2048
    b=root('smoke','0.8B',7)
    ev=list(rows(b/'M/attempts.jsonl'))
    assert any(r['event']=='start' and r['step']==1 and r['used']>0 for r in ev)
    assert [r['step'] for r in rows(b/'M/events.jsonl')]==[1,2]
    for a in ['C','E']:assert read(b/a/'parent.json')['parent']==read(b/'M/complete.json')['sha256']
    output=W/'configs/lock.json'
    if output.exists():assert read(output)['signature']==signature()
    else:
        save(output,dict(extended_probe=digest(root('smoke','27B',7)/'long/result.json'),utc=now(),signature=signature(),protocol=cfg,core_ids=[r['id'] for r in rows(D/'core.jsonl')],dev_ids=[r['id'] for r in rows(D/'dev.jsonl')],visibility=digest(D/'visibility.json'),test_receipt=digest(W/'logs/tests.json')))
def preflight():
    for n,f in [('weights','weights'),('encode','encoded'),('audit','audit')]:
        if not (D/f'{f}.json').exists():subprocess.run([sys.executable,f'src/{n}.py'],check=True)
    verify_data()
    if not (W/'logs/tests.json').exists() or read(W/'logs/tests.json')['tests']!=digest(W/'src/tests.py') or read(W/'logs/tests.json')['signature']!=signature():subprocess.run([sys.executable,'src/tests.py'],check=True)
    validate_tests();refresh(gpus=cards())
def main(action='resume',scale=None,stage=None,seed='7'):
    claim();preflight()
    if action=='preflight':return
    assert action in ['resume','smoke','train','eval']
    def queue(mode,order,seed):
        pending={s:list(plan(mode,s,seed)) for s in order}
        while pending:
            ready=[]
            for s,tasks in list(pending.items()):
                while tasks:
                    t=tasks[0]
                    if (mode=='formal' or action=='smoke') and stage and stage!=t:tasks.pop(0);continue
                    if action=='eval' and t in cfg['budgets']:tasks.pop(0);continue
                    if action=='train' and t not in cfg['budgets']:tasks.pop(0);continue
                    if done(root(mode,s,seed),t) or t=='select':
                        launch(mode,s,seed,t);tasks.pop(0);continue
                    ready.append((s,t));break
                if not tasks:
                    del pending[s]
                    if mode=='formal' and action=='resume' and not stage and (W/'src/summarize.py').exists():
                        result=subprocess.run([sys.executable,'src/summarize.py'])
                        if result.returncode:journal(J,status='FAILED',reason='summary error, continue remaining scales',exit_code=result.returncode)
            if ready:
                if (W/'logs/pause_after_stage').exists():
                    refresh(dict(status='PENDING',reason='阶段边界暂停'));raise SystemExit(0)
                free=max([r['free'] for r in cards() if r['name']=='NVIDIA RTX 6000D']+[0])
                candidate=next(((s,t) for s,t in ready if required(s,t)<=free),min(ready,key=lambda x:required(*x)))
                s,t=candidate
                launch(mode,s,seed,t);pending[s].pop(0)
    if action in ['resume','smoke']:
        queue('smoke',[scale] if action=='smoke' and scale else ['27B','4B','0.8B'],7)
        if action=='smoke':return
    freeze()
    queue('formal',[scale] if scale else list(scales),int(seed))
    refresh(dict(status='DONE',reason='本次调度范围执行结束，检查验收结果'))
if __name__=='__main__':
    try:main(*sys.argv[1:])
    except Exception as e:
        traceback.print_exc();journal(J,status='FAILED',reason=str(e));refresh(dict(status='FAILED',reason=str(e)));raise
