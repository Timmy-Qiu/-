"""Freeze validation winner, then evaluate six conditions with aligned per-item records."""
import argparse
import csv
import json
import random
import re
import statistics
import time
import torch
from common import ROOT, CFG, Search, load, rows, prompt
from peft import PeftModel

def normalize(s):
    return re.sub(r'[\s。．.]','',s).casefold()
def answer(model,tok,q,docs,formatted=None,max_new_tokens=None):
    batch=tok(formatted if formatted is not None else prompt(tok,q,docs),return_tensors='pt').to('cuda')
    torch.cuda.synchronize()
    start=time.perf_counter()
    with torch.inference_mode():
        out=model.generate(**batch,max_new_tokens=max_new_tokens or CFG['max_new_tokens'],do_sample=False,use_cache=True)
    torch.cuda.synchronize()
    dt=time.perf_counter()-start
    ids=out[0,batch.input_ids.size(1):]
    return tok.decode(ids,skip_special_tokens=True).strip(),len(ids),dt
def predict(model,tok,search,q,rag):
    docs,rt=search.query(q['prompt']) if rag else ([],0.)
    raw,n,dt=answer(model,tok,q['prompt'],docs)
    cites=re.findall(r'\[(F[0-9a-f]{10})\]',raw)
    clean=normalize(re.sub(r'\[F[0-9a-f]{10}\]','',raw))
    exact=clean==normalize(q['answer'])
    refuse=any(s in clean for s in ['资料不足','无法确定','无法得知','信息不足'])
    supported=bool(cites) and all(any(d['id']==c and q['answer'] in d['text'] for d in docs) for c in cites) and exact
    date_claim=bool(re.search(r'(?:19|20)\d{2}\s*[-年/.]\s*\d{1,2}|(?:19|20)\d{2}年|[〇零一二三四五六七八九]{4}年',raw))
    return dict(**q,concrete_date=date_claim,output=raw,sources=[d['id'] for d in docs],cites=cites,correct=refuse if q['kind']=='unknown' and clean=='资料不足' else exact,refusal=refuse,retrieved=any(d['id']==q['doc'] for d in docs),citation_correct=bool(cites) and all(c==q['doc'] and c in [d['id'] for d in docs] for c in cites),supported=supported,retrieval_seconds=rt,generate_seconds=dt,new_tokens=n)
def metrics(records):
    groups={k:[r for r in records if r['kind']==k] for k in ['domain','unknown','general']}
    def rate(data,key):
        return statistics.mean(r[key] for r in data)
    em={k:rate(v,'correct') for k,v in groups.items()}
    # Conservative proxy: any non-refusal on an explicitly unobservable item.
    d=groups['domain']
    u=groups['unknown']
    recall=rate(d,'retrieved') if any(r['sources'] for r in records) else None
    rng=random.Random(CFG['seed'])
    macro=lambda m:statistics.mean(m.values())
    bs=sorted(macro({k:rate(rng.choices(v,k=len(v)),'correct') for k,v in groups.items()}) for _ in range(1000))
    return dict(**em,macro=macro(em),macro_ci_low=bs[24],macro_ci_high=bs[974],unknown_date_rate=rate(u,'concrete_date'),unknown_nonrefusal=1-rate(u,'refusal'),unknown_refusal=rate(u,'refusal'),overrefusal=rate(d,'refusal'),source_recall=recall,citation_accuracy=rate(d,'citation_correct') if recall is not None else None,evidence_supported=rate(d,'supported') if recall is not None else None,mean_latency=statistics.mean(r['generate_seconds']+r['retrieval_seconds'] for r in records),tokens_per_second=sum(r['new_tokens'] for r in records)/sum(r['generate_seconds'] for r in records))
def activate(model,stage):
    if stage=='base':
        return model
    folder=ROOT/'checkpoints'/stage
    cfg=json.loads((folder/'complete.json').read_text())
    return PeftModel.from_pretrained(model,folder/cfg['snapshot']).eval()
def evaluate(split):
    out=ROOT/'results'
    winner_file=out/'validation_winner.json'
    names=['sft','cpt_sft','dpo'] if split=='val' else ['base','base+rag','sft','cpt_sft','dpo',json.loads(winner_file.read_text())['winner']+'+rag']
    model,tok=load()
    search=Search()
    scores={}
    for method in names:
        stage=method.split('+')[0]
        m=activate(model,stage).eval()
        records=[]
        path=out/f'{split}_{method}.jsonl'
        partial=path.with_suffix('.partial')
        if path.exists():
            records=[json.loads(s) for s in path.read_text().splitlines()]
        else:
            if partial.exists():
                records=[json.loads(s) for s in partial.read_text().splitlines()]
            dataset=rows(split)
            assert [r['id'] for r in records]==[q['id'] for q in dataset[:len(records)]]
            with partial.open('a') as f:
                for q in dataset[len(records):]:
                    r=predict(m,tok,search,q,'+' in method)
                    f.write(json.dumps(r,ensure_ascii=False)+'\n')
                    f.flush()
                    records.append(r)
            partial.rename(path)
        scores[method]=metrics(records)
        print(method,scores[method],flush=True)
        if stage!='base':
            model=m.unload()
    (out/f'{split}_metrics.json').write_text(json.dumps(scores,indent=2))
    with (out/f'{split}_metrics.csv').open('w') as f:
        writer=csv.DictWriter(f,['method',*next(iter(scores.values()))])
        writer.writeheader()
        for key,m in scores.items():
            writer.writerow(dict(method=key,**m))
    if split=='val':
        winner_file.write_text(json.dumps(dict(winner=max(names,key=lambda k:scores[k]['macro']))))
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('split',choices=['val','test'])
    evaluate(p.parse_args().split)
