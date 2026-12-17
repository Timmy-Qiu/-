"""Single-device, wall-time matched legal adaptation and held-out generation experiment."""
import csv
import hashlib
import json
import random
import re
import time
import zipfile

import torch
from peft import LoraConfig, PeftModel, get_peft_model, prepare_model_for_kbit_training
from common import ROOT, load
from npc_rag import MixedSearch, key
from public_law import context, public_prompt

CFG = json.loads((ROOT/'configs/b11.json').read_text())
DATA = ROOT/'data/b11'
RESULT = ROOT/'results/b11'
CKPT = ROOT/'checkpoints/b11'
for directory in (DATA,RESULT,CKPT):
    directory.mkdir(exist_ok=True)
TASK = '请只写一条最相关的法律名称和条号。'


def save(path, value):
    tmp = path.with_suffix('.tmp')
    tmp.write_text(json.dumps(value, ensure_ascii=False, indent=2))
    tmp.replace(path)


def prepare(search):
    rng = random.Random(CFG['seed'])
    with zipfile.ZipFile(ROOT/'data/stard/release.zip') as archive:
        base = 'STARD-main/data/'
        corpus = {d['id']:d for line in archive.open(base+'corpus.jsonl') if (d:=json.loads(line))}
        qs = json.loads(archive.read(base+'queries.json'))
        splits = {s:{int(l.split(b'\t')[0]) for l in archive.read(base+'example/'+s+'.query.txt').splitlines()} for s in ('train','dev')}
    assert splits['train'].isdisjoint(splits['dev'])
    rng.shuffle(qs)
    seen = set()
    def questions(split):
        out = []
        for q in qs:
            text = q['问题'].strip()
            if q['query_id'] not in splits[split] or not q['match_id'] or text in seen:
                continue
            seen.add(text)
            gold = [corpus[i]['name'] for i in q['match_id']]
            out.append(dict(id=f"stard-{q['query_id']}",kind='domain',question=text,prompt=text+'\n'+TASK,gold=gold))
        return out
    held = questions('dev')
    train = questions('train')
    extras = [json.loads(l) for l in (ROOT/'data/npc_sft/train.jsonl').read_text().splitlines()]
    disc = [d for d in extras if d['source'].startswith('DISC') and d['prompt'].rsplit('问题：',1)[-1].strip() not in seen]
    sft = []
    prefs = []
    for q,d in zip(train,disc):
        sft.extend([(q['prompt'],q['gold'][0]),(d['prompt'],d['answer'])])
        candidates = search.search(q['question'],5)
        neg = next((x['name'] for x in candidates if key(x['name']) not in {key(s) for s in q['gold']}),None)
        if neg:
            prefs.append((q['prompt'],q['gold'][0],neg))
    cpt = [d['name']+'\n'+d['content'] for d in search.docs if d['source']=='npc' and d.get('article')]
    rng.shuffle(cpt)
    offset = 0
    for split in ('validation','test'):
        n,u,g = CFG[split]
        items = held[offset:offset+n]
        offset += n
        for j in range(u):
            number = rng.randrange(10000000,99999999)
            question = f'档案号{number}的劳动仲裁案件，裁决书实际送达日期是哪一天？' if j%2 else f'申请编号{number}的行政许可实际批准日期是哪一天？'
            items.append(dict(id=f'{split}-u{j}',kind='unknown',question=question,prompt=question+'仅输出日期；缺少个案材料请回答“资料不足”。',gold=['资料不足']))
        for j in range(g):
            a,b=rng.sample(range(12,99),2)
            op='+' if j%2 else '-'
            question=f'计算 {a} {op} {b}，只输出整数。'
            items.append(dict(id=f'{split}-g{j}',kind='general',question=question,prompt=question,gold=[str(a+b if op=='+' else a-b)]))
        save(DATA/(split+'.json'),items)
    save(DATA/'sft.json',sft)
    save(DATA/'preferences.json',prefs)
    save(DATA/'cpt.json',cpt[:256])
    files = [DATA / (name+'.json') for name in ('cpt','preferences','sft','test','validation')]
    counts = {f.stem: len(json.loads(f.read_text())) for f in files}
    save(DATA/'manifest.json', dict(counts=counts, sha256={f.name:hashlib.sha256(f.read_bytes()).hexdigest() for f in files}))
    return sft,prefs,cpt[:256]


def attach(base,parent=None):
    if parent:
        return PeftModel.from_pretrained(base,CKPT/parent,is_trainable=True)
    torch.manual_seed(CFG['seed'])
    return get_peft_model(base,LoraConfig(r=CFG['rank'],lora_alpha=CFG['alpha'],lora_dropout=0,target_modules=['q_proj','v_proj'],task_type='CAUSAL_LM'))


def train_phase(model,tok,stage,data,reference=None):
    rng=random.Random(CFG['seed'])
    data=list(data)
    rng.shuffle(data)
    def encode(row):
        if stage=='cpt':
            ids=tok.encode(row,add_special_tokens=False)[:CFG['max_length']-1]+[tok.eos_token_id]
            return ids,0
        prefix=tok.encode(public_prompt(tok,row[0]),add_special_tokens=False)
        target=tok.encode(row[1],add_special_tokens=False)+[tok.eos_token_id]
        if len(prefix)+len(target)>CFG['max_length']:
            return None
        return prefix+target,len(prefix)
    def loss(seq):
        ids,off=seq
        x=torch.tensor([ids],device='cuda')
        y=x.clone()
        y[:,:off]=-100
        with torch.autocast('cuda',dtype=torch.bfloat16):
            return model(input_ids=x,labels=y,use_cache=False).loss
    model.train()
    optim=torch.optim.AdamW((p for p in model.parameters() if p.requires_grad),lr=CFG['lr'])
    torch.cuda.reset_peak_memory_stats()
    torch.cuda.synchronize()
    start=time.monotonic()
    steps=tokens=0
    for row in data:
        seq=encode(row)
        if seq is None:
            continue
        optim.zero_grad()
        if stage=='dpo':
            neg=encode((row[0],row[2]))
            if neg is None:
                continue
            def margin():
                return -loss(seq)*(len(seq[0])-seq[1])+loss(neg)*(len(neg[0])-neg[1])
            ref=reference(row,seq,neg)
            objective=-torch.nn.functional.logsigmoid(CFG['beta']*(margin()-ref))
            tokens+=2*(len(seq[0])+len(neg[0]))
        else:
            objective=loss(seq)
            tokens+=len(seq[0])
        objective.backward()
        torch.nn.utils.clip_grad_norm_(model.parameters(),1.0,error_if_nonfinite=True)
        optim.step()
        steps+=1
        torch.cuda.synchronize()
        if time.monotonic()-start>=CFG['seconds_per_half']:
            break
    elapsed=time.monotonic()-start
    assert steps and elapsed>=CFG['seconds_per_half'], (stage,steps,elapsed)
    peak=torch.cuda.max_memory_allocated()/2**30
    save_at=time.monotonic()
    model.save_pretrained(CKPT/stage,save_embedding_layers=False)
    return dict(stage=stage,steps=steps,seconds=elapsed,save_seconds=time.monotonic()-save_at,tokens=tokens,peak_gib=peak)


def run():
    search=MixedSearch()
    sft,prefs,cpt=prepare(search)
    t=time.monotonic()
    base,tok=load()
    base=prepare_model_for_kbit_training(base,use_gradient_checkpointing=True,gradient_checkpointing_kwargs={'use_reentrant':False})
    load_seconds=time.monotonic()-t
    stages={}
    for name,parent,data in [('sft_half',None,sft),('sft','sft_half',sft[1::2]+sft[::2]),('cpt',None,cpt),('cpt_sft','cpt',sft),('dpo','sft_half',prefs)]:
        model=attach(base,parent)
        reference=None
        if name=='dpo':
            model.load_adapter(CKPT/parent,adapter_name='reference',is_trainable=False)
            model.set_adapter('default')
            @torch.no_grad()
            def reference(row,pos,neg):
                model.set_adapter('reference')
                model.eval()
                vals=[]
                for ids,n in (pos,neg):
                    x=torch.tensor([ids],device='cuda')
                    y=x.clone()
                    y[:,:n]=-100
                    with torch.autocast('cuda',dtype=torch.bfloat16):
                        vals.append(-model(input_ids=x,labels=y,use_cache=False).loss*(len(ids)-n))
                model.set_adapter('default')
                model.train()
                return vals[0]-vals[1]
        stages[name]=train_phase(model,tok,name,data,reference)
        save(RESULT/'training.json',dict(load_seconds=load_seconds,stages=stages))
        print(stages[name],flush=True)
        base=model.unload()
    del model,base
    import gc
    gc.collect()
    torch.cuda.empty_cache()


def evaluate():
    search=MixedSearch()
    base,tok=load()
    training=json.loads((RESULT/'training.json').read_text())['stages']
    chains={'base':[],'sft':['sft_half','sft'],'cpt_sft':['cpt','cpt_sft'],'dpo':['sft_half','dpo']}
    def condition(method,items,split):
        nonlocal base
        stage=method.split('+')[0]
        model=base if stage=='base' else PeftModel.from_pretrained(base,CKPT/stage)
        model.eval()
        out=[]
        begin=time.monotonic()
        tok.padding_side = 'left'
        for first in range(0,len(items),CFG['eval_batch_size']):
            batch=items[first:first+CFG['eval_batch_size']]
            passages=[search.search(q['question'],CFG['rag_top_k']) if method.endswith('+rag') else [] for q in batch]
            tasks=[context(q['prompt'],docs) if docs else q['prompt'] for q,docs in zip(batch,passages)]
            inputs=tok([public_prompt(tok,task) for task in tasks],padding=True,return_tensors='pt').to('cuda')
            with torch.inference_mode():
                ids=model.generate(**inputs,max_new_tokens=CFG['max_new_tokens'],do_sample=False,use_cache=True)
            outputs=tok.batch_decode(ids[:,inputs.input_ids.shape[1]:],skip_special_tokens=True)
            for q,docs,raw in zip(batch,passages,outputs):
                cleaned=raw.strip().strip('。.')
                if q['kind']=='domain':
                    good=key(cleaned) in {key(v) for v in q['gold']}
                else:
                    good=cleaned in q['gold']
                out.append(dict(**q,output=raw,correct=good,sources=[d['id'] for d in docs],invented_date=bool(re.search(r'\d{4}\s*[-年/.]|[〇零一二三四五六七八九]{4}年',raw))))
        elapsed=time.monotonic()-begin
        save(RESULT/(split+'_'+method+'.json'),out)
        score={k:sum(r['correct'] for r in out if r['kind']==k)/sum(r['kind']==k for r in out) for k in ('domain','general','unknown')}
        u=[r for r in out if r['kind']=='unknown']
        score.update(macro=sum(score.values())/3,hallucinated_date=sum(r['invented_date'] for r in u)/len(u),eval_seconds=elapsed,train_gpu_hours=sum(training[k]['seconds'] for k in chains[stage])/3600)
        if stage!='base':
            base=model.unload()
        print(split,method,score,flush=True)
        return score
    val=json.loads((DATA/'validation.json').read_text())
    scores={m:condition(m,val,'val') for m in CFG['tie_order']}
    best=max(scores,key=lambda m:scores[m]['macro'])
    save(RESULT/'selection.json',dict(winner=best,validation=scores))
    test=json.loads((DATA/'test.json').read_text())
    summary={m:condition(m,test,'test') for m in ['base','base+rag',*CFG['tie_order'],best+'+rag']}
    for m,v in summary.items():
        v['general_delta']=v['general']-summary['base']['general']
    with (RESULT/'comparison.csv').open('w') as f:
        w=csv.DictWriter(f,fieldnames=['method',*summary['base']])
        w.writeheader()
        w.writerows(dict(method=m,**v) for m,v in summary.items())


if __name__=='__main__':
    import sys
    if sys.argv[1]=='train':
        run()
    elif sys.argv[1]=='eval':
        evaluate()
