"""Additional 27B smoke case. Training only, long citation plus mixed tasks, never a formal parent."""
from net import *
from state import root,endpoint
def main():
    s='27B';b=root('smoke',s,7);p=b/'long';p.mkdir(exist_ok=True)
    src,h=endpoint(b,'M')
    if (p/'result.json').exists():
        out=read(p/'result.json')
        assert out['parent']==h and out['code']==digest(Path(__file__)) and out['net']==digest(W/'src/net.py')
        return
    data=list(rows(D/'train_grpo.jsonl'))
    longest=max(data,key=lambda r:len(r['x']))
    batch=[longest]+[next(r for r in data if r['task']==task and r!=longest) for task in ['choice','citation','joint']]
    seed_all(7);t,m=load(s,src,True)
    m.load_adapter(str(src),adapter_name='reference',is_trainable=False);m.set_adapter('default')
    before=stamp(m);assert before==stamp(m,'reference')
    ps=params(m);opt=torch.optim.AdamW(ps,lr=5e-6,weight_decay=0.)
    opt.zero_grad(set_to_none=True);torch.cuda.reset_peak_memory_stats();start=sync()
    stats=grpo(m,t,batch)
    grad=torch.nn.utils.clip_grad_norm_(ps,1.,error_if_nonfinite=True)
    opt.step();dt=sync()-start
    assert stamp(m,'reference')==before and stamp(m)!=before and digest(src/H)==h
    save(p/'result.json',dict(parent=h,code=digest(Path(__file__)),net=digest(W/'src/net.py'),longest=len(longest['x']),peak_mib=torch.cuda.max_memory_allocated()/2**20,reserved_mib=torch.cuda.max_memory_reserved()/2**20,seconds=dt,grad=float(grad),**stats))
if __name__=='__main__':main()
