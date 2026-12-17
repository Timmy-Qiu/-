from common import *
import numpy as np
from transformers import AutoTokenizer
def build():
    meta={};tk={}
    for s in scales:
        t=AutoTokenizer.from_pretrained(model(s),local_files_only=True)
        eos=t.convert_tokens_to_ids('<|im_end|>')
        tk[s]=dict(tokenizer=digest(model(s)/'tokenizer.json'),template=sha(t.chat_template),render=chat(t,'法律条文'),backend=sha(t.backend_tokenizer.to_str()),eos=eos)
        print(s,tk[s])
    assert all(len({r[k] for r in tk.values()})==1 for k in ('render','tokenizer','backend','eos'))
    meta['tokenizers']=tk
    # Last model is 27B. Check every independently encoded item against both historical arrays.
    raw=V/'processed';assert s=='27B' and t.eos_token_id==eos
    cpt=sorted(rows(raw/'laws_train.jsonl'),key=lambda r:sha('7/doc/'+r['id']))
    seq=[];docs=[]
    for r in cpt:
        start=len(seq);seq+=ids(t,redact(r['text']))+[eos]
        docs.append(dict(id=r['id'],start=start,end=min(len(seq),5000000)))
        if len(seq)>=5000000:break
    seq=np.array(seq[:5000000],dtype=np.int32);seq[-1]=eos
    assert len(docs)==1754
    np.save(D/'cpt.npy',seq);lines(D/'docs.jsonl',docs)
    for sub in ['test2','test3']:
        cc=read(raw/sub/'cpt_freeze.json')['train']
        assert cc['documents']==[r['id'] for r in docs] and cc['source_sha256']==digest(raw/'laws_train.jsonl')
        assert cc['sha256']==digest(D/'cpt.npy')==digest(raw/sub/'cpt_train.npy')
    meta['cpt']=dict(documents=len(docs),tokens=len(seq),targets=len(seq)-2442,source=cc['source_sha256'])
    print(meta['cpt'])
    out=[];counts=collections.defaultdict(collections.Counter)
    for r in rows(S/'train_sft.jsonl'):
        msg=r['messages'];assert [x['role'] for x in msg]==['system','user','assistant'] and msg[0]['content']==SYS
        x=ids(t,chat(t,msg[1]['content']));y=ids(t,msg[2]['content'])+[eos]
        assert len(y)>1 and t.decode(y[:-1])==msg[2]['content']
        c=counts[r['source']];c['raw']+=1
        if len(x)+len(y)>2048:c['too_long']+=1;continue
        c.update(accepted=1,targets=len(y),tokens=len(x)+len(y))
        out.append(dict(id=r['id'],group_id=r['group_id'],ids=x+y,labels=[-100]*len(x)+y))
    assert len(out)==18839
    lines(D/'mix.jsonl',out)
    for sub in ['test2','test3']:
        assert digest(D/'mix.jsonl')==digest(raw/sub/'mix20k_train.jsonl')==read(raw/sub/'mix20k_freeze.json')['train']['sha256']
    meta['sft']=counts;print(counts)
    for name,n in [('train_grpo',988),('dpo2k_with_cases',1978)]:
        pool=[];counts=collections.Counter()
        for r in rows(S/f'{name}.jsonl'):
            x=ids(t,chat(t,r['prompt']))
            length=max([len(ids(t,r[k]))+1 for k in ['chosen','rejected'] if k in r],default=96)
            if len(x)+length>2048:counts['too_long']+=1;continue
            counts[r.get('task',r['source'])]+=1
            pool.append(dict(**r,x=x))
        assert len(pool)==n
        meta[name]=counts;lines(D/(name+'.jsonl'),pool)
    meta['hashes']={n:digest(D/n) for n in ['cpt.npy','docs.jsonl','mix.jsonl','train_grpo.jsonl','dpo2k_with_cases.jsonl']}
    save(D/'encoded.json',meta)
if __name__=='__main__':build()
