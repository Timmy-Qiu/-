from common import *
CFG=W/'configs/protocol.json'
cfg=read(CFG)
def root(mode,s,seed):
    assert mode in ['smoke','formal'] and s in scales and seed in [7,17,42]
    return W/mode/s/str(seed)
def data_id():
    return {f:digest(D/f) for f in ['encoded.json','audit.json','weights.json','history.json']}
def code_id():
    return {n:digest(W/'src'/n) for n in ('common.py','state.py','net.py','train.py','reward.py','citation_v2.py','eval_citation.py','infer.py','metrics.py','worker.py')}
def signature():return dict(config=digest(CFG),data=data_id(),code=code_id(),aliases=digest(W/'configs/legal_aliases.json'))
def verify_data():
    for d,k in [('encoded','hashes'),('audit','files')]:
        for n,h in read(D/(d+'.json'))[k].items():assert digest(D/n)==h,n
    for s,r in read(D/'weights.json').items():
        assert digest(manifest(s))==r['manifest']
        for n,v in r['files'].items():
            z=(model(s)/n).stat();assert [z.st_size,z.st_mtime_ns]==v,n
    for n,h in read(V/'manifests/freeze.json')['files'].items():
        if n in ['stard_development.jsonl','test_gold.jsonl','train_sft.jsonl','dev.jsonl']:assert digest(S/n)==h
def endpoint(base,a):
    if a=='A':return None,digest(manifest(base.parent.name))
    p=base/a;c=read(p/'complete.json');loc=p/c['dir']
    assert c['sha256']==digest(loc/H) and c['config']==digest(loc/'adapter_config.json')
    assert c['run']==read(p/'parent.json')['run']
    return loc,c['sha256']
def parent(base,a):
    name=cfg['parents'][a]
    if name.startswith('V2'):
        assert base.parent.name=='0.8B' and base.name=='7'
        run='64d4e9d06c967c23' if a=='X5' else '130b280e69fcc647'
        r=next(r for r in read(D/'history.json') if r['path'].endswith(run))
        p=V/r['path'];c=read(p/'complete.json');path=p/c['last']
        assert digest(path/H)==c['last_sha256']==r['last']
        return path,r['last']
    return endpoint(base,'A' if name=='base' else name)
def check_complete(p):
    c=read(p/'complete.json')
    if 'dir' in c:
        endpoint(p.parent,p.name)
        assert digest(p/c['dir']/'training.pt')==c['state']
        assert digest(p/'events.jsonl')==c['events']
    else:
        assert c['sha256']==digest(p/'predictions.jsonl')
    return c
def predictive_limit(used,budget,history):
    import statistics
    return not history or budget-used>=.85*statistics.median(history[-5:])
