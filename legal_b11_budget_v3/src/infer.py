from state import *
from net import *
from metrics import checked,select
def prompt(t,r,evidence,limit):
    assert not set(r)&{'answer','gold','label','evidence_ids'}
    question=r['question']
    if r['source']=='stard':question+='\n请只输出最相关的一个引用，格式为《法名》第X条。'
    if r['source']=='CMMLU':question+='\n只输出正确选项字母。'
    def render(block):
        return ids(t,chat(t,(('资料：\n'+block+'\n\n') if block else '')+'问题：'+question))
    cap=4096-limit;trunc=len(render(''))>cap
    if trunc:
        q=ids(t,question);half=(cap-128)//2
        question=t.decode(q[:half])+'\n[中段省略]\n'+t.decode(q[-half:])
    block='';visible=[];partial=False
    for h in evidence:
        addition=h['name']+'\n'+h['body']
        proposed=(block+'\n'+addition).strip()
        if len(render(proposed))>cap:
            room=cap-len(render(block))-12
            if room>=20:
                block=(block+'\n'+t.decode(ids(t,addition)[:room])).strip()
                visible.append(h['chunk_id']);partial=True
            break
        block=proposed;visible.append(h['chunk_id'])
    x=render(block);assert len(x)<=cap
    return x,dict(visible=visible,partial=partial,truncated=trunc,block_hash=sha(block),prompt_hash=sha(js(x)))
def recover(p,keys,h,run):
    f=p/'predictions.jsonl'
    if (p/'complete.json').exists():return len(checked(p,keys))
    if not f.exists():return 0
    n=0
    with f.open('r+b') as stream:
        while True:
            pos=stream.tell();line=stream.readline()
            if not line:break
            if not line.endswith(b'\n'):
                (p/f'interrupted-{time.time_ns()}.bin').write_bytes(line)
                stream.truncate(pos);break
            r=json.loads(line);check=r.pop('checksum')
            assert check==sha(js(r)) and r['run']==run and r['id']==keys[n] and r['model_hash']==h
            n+=1
    return n
def predict(base,task):
    s=base.parent.name;smoke=base.parents[1].name=='smoke'
    kind,a=task.split('-');p=base/task;p.mkdir(parents=True,exist_ok=True)
    if kind=='test':
        assert not smoke
        winner=select(base)
    src,h=endpoint(base,('A' if a=='B' else winner if a=='F' else a))
    use_rag=a in 'BF';limit=96
    if kind=='ppl':
        items=[dict(id=sha(k),source=source,text=text) for source,items_ in read(D/'ppl.json').items() for k,text in items_]
    elif kind in ('dev','test'):
        items=list(rows(D/('dev.jsonl' if kind=='dev' else 'core.jsonl')))
        if smoke:items=items[:2]
    else:raise ValueError(task)
    keys=[r['id'] for r in items];assert len(keys)==len(set(keys))
    meta=dict(task=task,model_hash=h,signature=signature(),ids=sha(js(keys)),smoke=smoke,scale=s,seed=base.name)
    run=sha(js(meta))
    if (p/'meta.json').exists():assert read(p/'meta.json')==meta
    else:save(p/'meta.json',meta)
    start=recover(p,keys,h,run)
    if (p/'complete.json').exists():return
    rag=read(D/'rag.json') if use_rag else {}
    seed_all(int(base.name));t,m=load(s,src)
    from transformers import LogitsProcessor,LogitsProcessorList
    class First(LogitsProcessor):
        stamp=None
        def __call__(self,input_ids,scores):
            if self.stamp is None:self.stamp=sync()
            return scores
    with torch.inference_mode():
        z=tensor(ids(t,'法律条文'))
        m.generate(input_ids=z,attention_mask=torch.ones_like(z),do_sample=False,max_new_tokens=1,pad_token_id=t.pad_token_id)
        for r in items[start:]:
            row=dict(id=r['id'],source=r['source'],run=run,model_hash=h)
            if kind=='ppl':
                x=ids(t,r['text'])[:2047]+[t.eos_token_id]
                before=sync();loss=lm_loss(m,x,len(x)-1).item()
                row.update(targets=len(x)-1,nll=loss,seconds=sync()-before)
            else:
                cache=rag.get(r['id'],{})
                if use_rag:assert cache['query']==sha(r['question']) and len(cache['hits'])==3
                x,visible=prompt(t,r,cache.get('hits',[]),limit);z=tensor(x);timer=First()
                before=sync()
                y=m.generate(input_ids=z,attention_mask=torch.ones_like(z),do_sample=False,max_new_tokens=limit,pad_token_id=t.pad_token_id,logits_processor=LogitsProcessorList([timer]))
                dt=sync()-before;new=y[0,len(x):].tolist()
                row.update(group_id=r['group_id'],task=r['task'],input_tokens=len(x),output_tokens=len(new),prediction=redact(t.decode(new,skip_special_tokens=True)).strip(),last_token=new[-1],generation_seconds=dt,first_token_seconds=timer.stamp-before,legacy_search_s=cache.get('legacy_search_s',0),**visible)
            row.update(peak_mib=torch.cuda.max_memory_allocated()/2**20)
            row['checksum']=sha(js(row))
            with (p/'predictions.jsonl').open('a') as f:f.write(js(row)+'\n')
    assert recover(p,keys,h,run)==len(items)
    save(p/'complete.json',dict(n=len(keys),run=run,sha256=digest(p/'predictions.jsonl'),model_hash=h,utc=now()))
    checked(p,keys)
