from infer import *
from train import lr_at,pool
import tempfile
def reject(f):
    try:f()
    except (AssertionError,ValueError,KeyError):return
    raise AssertionError('invalid artifact accepted')
def tests():
    verify_data()
    t=AutoTokenizer.from_pretrained(model('27B'),local_files_only=True)
    rag=read(D/'rag.json');inputs=list(rows(D/'core.jsonl'))
    reject(lambda:prompt(t,dict(inputs[0],gold='SENTINEL'),[],96))
    prompts={}
    for r in inputs:
        variants=[]
        for ev in [[],rag[r['id']]['hits']]:
            z,visible=prompt(t,r,ev,96);variants.append(dict(n=len(z),**visible))
        prompts[r['id']]=variants
    save(D/'visibility.json',prompts)
    print('prompts',len(inputs),collections.Counter(len(v[1]['visible']) for v in prompts.values()))
    with tempfile.TemporaryDirectory(dir=W/'tmp') as directory:
        p=Path(directory);r=dict(id='x',run='r',model_hash='m',prediction='example');r['checksum']=sha(js(r))
        f=p/'predictions.jsonl';save(f,js(r)+'\n{"bad"')
        for _ in range(2):assert recover(p,['x'],'m','r')==1
        save(p/'complete.json',dict(n=1,sha256=digest(f),run='r',model_hash='m'))
        assert len(checked(p))==1
        save(f,js(dict(r,prediction='other'))+'\n')
        reject(lambda:recover(p,['x'],'m','r'))
        (p/'complete.json').unlink();reject(lambda:recover(p,['x'],'m','r'))
    assert not predictive_limit(599,600,[7,8]) and predictive_limit(590,600,[7,8])
    assert lr_at('M',2999)==lr_at('D',2999)==lr_at('C',2999)>lr_at('C',3500)
    data=pool('M',True);assert len(data[0]['ids'])==2048
    assert sum(x['n'] for x in data)==2836953 and sum(x['n'] for x in pool('P',False))==4997558
    gr=pool('E',False)
    assert len(gr)==988 and max(len(r['x']) for r in gr)==1939
    assert set(r['task'] for r in gr)=={'choice','citation','joint'}
    assert all(len(r['x'])+96<=2048 for r in gr)
    for r in rows(D/'dev.jsonl'):prompt(t,r,[],96)
    assert len({r['group_id'] for r in inputs})==486
    assert all(len(v[1]['visible'])==3 and not v[1]['partial'] for v in prompts.values())
    print('OK')
    save(W/'logs/tests.json',dict(status='DONE',signature=signature(),tests=digest(Path(__file__)),visibility=digest(D/'visibility.json')))
if __name__=='__main__':tests()
