from state import *
from net import *
import shutil,uuid
def lr_at(stage,elapsed):
    lr,cap=(1e-4,600) if stage=='P' else (5e-6,600) if stage=='E' else (5e-5,3600)
    fraction=min(1.,elapsed/cap)
    return lr*(max(.1,fraction/.03) if fraction<.03 else .5*(1+math.cos(math.pi*(fraction-.03)/.97)))
def pool(stage,smoke):
    if stage=='P':
        x=np.load(D/'cpt.npy')
        return [dict(id='pack-'+str(i//2048),ids=x[i:i+2048],n=len(x[i:i+2048])-1) for i in range(0,len(x),2048)]
    if stage=='E':
        data=list(rows(D/'train_grpo.jsonl'))
        return [r for r in data if r['task']=='choice'] if smoke else data
    data=list(rows(D/'mix.jsonl'))
    for r in data:
        y=r.pop('labels');k=next(j for j,v in enumerate(y) if v!=-100)
        assert 0<k<len(y)<=2048 and y[k:]==r['ids'][k:] and y[-1]==248046
        r['n']=len(y)-k
    if smoke:data.sort(key=lambda r:-len(r['ids']))
    if stage=='Mix':
        stard={r['id'] for r in rows(S/'train_sft.jsonl') if r['source']=='stard'}
        extra=[r for r in data if r['id'] in stard]*7
        assert len(extra)==436*7
        from itertools import chain
        data=list(chain.from_iterable([r]+extra[j*len(extra)//len(data):(j+1)*len(extra)//len(data)] for j,r in enumerate(data)))
    return data
def restore(loc,opt):
    z=torch.load(loc/'training.pt',map_location='cpu',weights_only=False)
    opt.load_state_dict(z['optimizer']);torch.set_rng_state(z['cpu']);torch.cuda.set_rng_state(z['cuda'])
    random.setstate(z['python']);np.random.set_state(z['numpy'])
    return z['scheduler']
def checkpoint(p,m,opt,state):
    name=f"step-{state['step']:06d}-{uuid.uuid4().hex[:8]}"
    tmp=p/('.'+name);tmp.mkdir()
    m.save_pretrained(str(tmp),selected_adapters=['default'],save_embedding_layers=False)
    torch.save(dict(optimizer=opt.state_dict(),scheduler=state,cpu=torch.get_rng_state(),cuda=torch.cuda.get_rng_state(),python=random.getstate(),numpy=np.random.get_state()),tmp/'training.pt')
    info=dict(dir=name,step=state['step'],used=state['used'],sha256=digest(tmp/H),config=digest(tmp/'adapter_config.json'),state=digest(tmp/'training.pt'))
    tmp.rename(p/name);save(p/'last.json',info)
    return info
def train(base,a):
    s=base.parent.name;seed=int(base.name);smoke=base.parents[1].name=='smoke'
    p=base/a;p.mkdir(parents=True,exist_ok=True)
    if (p/'complete.json').exists():return check_complete(p)
    src,h=parent(base,a)
    budget=cfg['budgets'][a] if not smoke else 180
    cap=(2 if a=='M' else 4 if a=='E' else 1) if smoke else None
    meta=dict(scale=s,stage=a,seed=seed,smoke=smoke,parent=h,source=str(src or model(s)),budget=budget,cap=cap,signature=signature())
    meta['run']=sha(js(meta))
    if (p/'parent.json').exists():assert read(p/'parent.json')==meta
    else:save(p/'parent.json',meta)
    if a in ['C','E']:
        assert src.parent==base/'M' and read(base/'M/parent.json')['parent']==digest(manifest(s))
    data=pool(a,smoke);acc=4 if a=='E' else 1 if smoke else 16
    last=p/'last.json';prev=read(last) if last.exists() else None;loc=p/prev['dir'] if prev else None
    if prev:assert digest(loc/H)==prev['sha256'] and digest(loc/'training.pt')==prev['state'] and digest(loc/'adapter_config.json')==prev['config']
    seed_all(seed);t,m=load(s,loc or src,True)
    if a=='E':
        m.load_adapter(str(src),adapter_name='reference',is_trainable=False);m.set_adapter('default')
        ref=stamp(m,'reference')
        if not prev:assert stamp(m)==ref
    ps=params(m);opt=torch.optim.AdamW(ps,lr=lr_at(a,0),weight_decay=0. if a=='E' else .01)
    # Exercise a real training sequence before timing and reset RNG.
    t0=sync()
    lm_loss(m,[*ids(t,'法律条文'),t.eos_token_id],1).backward()
    opt.zero_grad(set_to_none=True)
    warm=sync()-t0
    seed_all(seed)
    if prev:
        st=restore(loc,opt);assert st['step']==prev['step'] and st['used']==prev['used'] and st['run']==meta['run']
    else:
        old=restore(src,opt) if a=='C' else {}
        st=dict(step=0,used=0.,offset=old.get('used',0.),cursor=old.get('cursor',0),before=stamp(m),events=[],run=meta['run'])
    log=p/'attempts.jsonl'
    journal(log,event='start',run=meta['run'],step=st['step'],used=st['used'],pid=os.getpid(),warmup_s=warm,parameters=sum(v.numel() for v in ps))
    torch.cuda.reset_peak_memory_stats()
    while not (p/'stop.json').exists():
        if cap and st['step']>=cap:break
        if smoke and a=='E' and st['step'] and stamp(m)!=st['before']:break
        if not predictive_limit(st['used'],budget,[r['seconds'] for r in st['events']]):break
        step=st['step']+1
        journal(log,event='begin',step=step,used=st['used'])
        start=sync();batch=[data[i%len(data)] for i in range(st['cursor'],st['cursor']+acc)]
        lr=lr_at(a,st['offset']+st['used'])
        for group in opt.param_groups:group['lr']=lr
        opt.zero_grad(set_to_none=True)
        metrics=grpo(m,t,batch) if a=='E' else lm_update(m,batch)
        grad=torch.nn.utils.clip_grad_norm_(ps,1.,error_if_nonfinite=True)
        opt.step();dt=sync()-start
        ev=dict(step=step,lr=lr,grad=float(grad),seconds=dt,peak_mib=torch.cuda.max_memory_allocated()/2**20,reserved_mib=torch.cuda.max_memory_reserved()/2**20,ids=[r['id'] for r in batch],**metrics)
        if st['used']+dt>budget:
            save(p/'stop.json',dict(discarded=ev,remaining=budget-st['used']));journal(log,event='discarded',step=step,seconds=dt);break
        st['used']+=dt;st['step']=step;st['cursor']+=acc;st['events'].append(ev)
        z=checkpoint(p,m,opt,st)
        journal(log,event='saved',step=step,seconds=dt,used=st['used'],save_s=time.monotonic()-start-dt,sha256=z['sha256'])
        if prev and prev['dir'].startswith('step-'):shutil.rmtree(p/prev['dir'])
        prev=z
        print(a,step,st['used'],metrics['loss'],flush=True)
        if smoke and s=='0.8B' and a=='M' and step==1:raise SystemExit(75)
    assert prev and st['step'] and prev['used']==st['used']
    if a=='E':assert stamp(m,'reference')==ref
    assert parent(base,a)[1]==h
    from safetensors.torch import load_file
    from peft import set_peft_model_state_dict
    set_peft_model_state_dict(m,load_file(str(p/prev['dir']/H)),adapter_name='default')
    assert stamp(m)!=st['before'],'no change in accepted adapter'
    lines(p/'events.jsonl',st['events'])
    save(p/'complete.json',dict(**prev,run=meta['run'],events=digest(p/'events.jsonl'),budget=budget,shortfall=budget-st['used'],cursor=st['cursor'],offset=st['offset'],parameters=sum(v.numel() for v in ps),reference=ref if a=='E' else None,after=stamp(m),before=st['before'],end=now()))
    return check_complete(p)
