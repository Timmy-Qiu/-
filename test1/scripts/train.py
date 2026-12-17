"""Single-card QLoRA stage with deterministic sampling and resumable adapter snapshots."""
import argparse
import fcntl
import hashlib
import json
import math
import os
import random
import time
from pathlib import Path
import torch
from peft import LoraConfig, PeftModel, get_peft_model, prepare_model_for_kbit_training
from common import ROOT, CFG, load, prompt, rows

def fingerprint(model):
    h=hashlib.sha256()
    for name,p in sorted(model.named_parameters()):
        if 'lora_' in name:
            h.update(p.detach().cpu().float().numpy().tobytes())
    return h.hexdigest()
def write_json(path, value):
    temporary=path.with_suffix('.tmp')
    temporary.write_text(json.dumps(value,indent=2))
    temporary.replace(path)

def run(stage,smoke):
    public_stage = stage in ('public_sft', 'npc_sft')
    begin=time.monotonic()
    random.seed(CFG['seed'])
    torch.manual_seed(CFG['seed'])
    prefix='smoke_' if smoke else ''
    out=ROOT/'checkpoints'/(prefix+stage)
    out.mkdir(exist_ok=True)
    done=out/'complete.json'
    if done.exists():
        return
    model,tok=load()
    model=prepare_model_for_kbit_training(model,use_gradient_checkpointing=True,gradient_checkpointing_kwargs={'use_reentrant':False})
    model.config.use_cache=False
    parent={'npc_sft':'public_sft','public_sft':'sft','cpt_sft':'cpt','dpo':'sft'}.get(stage)
    snapshots=sorted(out.glob('step-[0-9][0-9][0-9][0-9]'))
    prev=snapshots[-1] if snapshots else None
    origin=ROOT/'checkpoints'/(prefix+parent) if parent else None
    initial=None
    if origin:
        initial=json.loads((origin/'complete.json').read_text())
    path=prev or (origin/initial['snapshot'] if initial else None)
    if path:
        model=PeftModel.from_pretrained(model,path,is_trainable=True)
        expected=json.loads((path/'metrics.json').read_text())['fingerprint']
        assert fingerprint(model)==expected,'adapter inheritance mismatch'
    else:
        config=LoraConfig(r=CFG['rank'],lora_alpha=CFG['alpha'],target_modules=['q_proj','v_proj'],task_type='CAUSAL_LM',lora_dropout=0.0)
        model=get_peft_model(model,config)
    model.train()
    optim=torch.optim.AdamW((p for p in model.parameters() if p.requires_grad),lr=CFG['lr'])
    old=json.loads((prev/'metrics.json').read_text()) if prev else {}
    if prev:
        optim.load_state_dict(torch.load(prev/'optimizer.pt',map_location='cuda',weights_only=True))
    step=old.get('step',0)
    consumed=old.get('tokens',0)
    supervised=old.get('answer_or_next_tokens',0)
    prior=old.get('seconds',0.)
    chain_parent=initial['chain_seconds'] if initial else 0.
    data=rows({'cpt':'cpt','dpo':'dpo'}.get(stage,'train'))
    if public_stage:
        from public_law import OUT, public_prompt
        folder = ROOT / 'data/npc_sft' if stage == 'npc_sft' else OUT
        data = [json.loads(line) for line in (folder / 'train.jsonl').read_text().splitlines()]
    random.Random(CFG['seed']).shuffle(data)
    def sequence(q,answer=None):
        if stage=='cpt':
            ids=tok.encode(q['text'],add_special_tokens=False)[:CFG['length']-1]+[tok.eos_token_id]
            before=0
        else:
            formatted = public_prompt(tok, q['prompt']) if public_stage else prompt(tok,q['prompt'])
            pref=tok.encode(formatted,add_special_tokens=False)
            resp=tok.encode(answer or q['answer'],add_special_tokens=False)+[tok.eos_token_id]
            pref=pref[-(CFG['length']-len(resp)):]
            before=len(pref)
            ids=pref+resp
        x=torch.tensor([ids],device='cuda')
        labels=x.clone()
        labels[:,:before]=-100
        return x,labels
    def logp(q,a):
        x,y=sequence(q,a)
        n=(y[:,1:]!=-100).sum()
        with torch.autocast("cuda",dtype=torch.bfloat16):
            loss=model(input_ids=x,labels=y,use_cache=False).loss
        return -loss*n,x.numel()
    limit=1 if smoke else CFG['steps']
    accum=1 if smoke else CFG['accumulation']
    if public_stage and not smoke:
        assert len(data) % accum == 0
        limit = len(data) // accum
    reference_file=out/'reference.json'
    if stage=='dpo':
        if reference_file.exists():
            reference=json.loads(reference_file.read_text())
        else:
            model.eval()
            with torch.no_grad():
                reference={q['id']:(logp(q,q['chosen'])[0]-logp(q,q['rejected'])[0]).item() for q in data[:limit*accum]}
            write_json(reference_file,reference)
            model.train()
    reference_tokens=sum(sequence(q,a)[0].numel() for q in data[:limit*accum] for a in [q['chosen'],q['rejected']]) if stage=='dpo' else 0
    peak=old.get('peak_gib',0)
    elapsed=lambda: prior+time.monotonic()-begin
    while step<limit:
        if not public_stage and elapsed()>CFG['seconds_per_stage'] and step:
            break
        if chain_parent+elapsed()>CFG['gpu_hours_per_chain']*3600:
            raise RuntimeError('chain budget exhausted')
        optim.zero_grad()
        for j in range(accum):
            q=data[step*accum+j]
            if stage=='dpo':
                c,n=logp(q,q['chosen'])
                r,m=logp(q,q['rejected'])
                loss=-torch.nn.functional.logsigmoid(CFG['dpo_beta']*(c-r-reference[q['id']]))
                consumed+=n+m
                supervised+=sum((sequence(q,a)[1][:,1:]!=-100).sum().item() for a in (q["chosen"],q["rejected"]))
            else:
                x,y=sequence(q)
                with torch.autocast('cuda',dtype=torch.bfloat16):
                    loss=model(input_ids=x,labels=y,use_cache=False).loss
                consumed+=x.numel()
                supervised+=(y[:,1:]!=-100).sum().item()
            if not torch.isfinite(loss):
                raise ValueError('nonfinite loss')
            (loss/accum).backward()
        norm=torch.nn.utils.clip_grad_norm_(model.parameters(),1.0,error_if_nonfinite=True).item()
        assert norm>0,'zero gradient'
        optim.step()
        torch.cuda.synchronize()
        step+=1
        if step%4==0 or step==limit or elapsed()>CFG['seconds_per_stage']:
            name=f'step-{step:04d}'
            staging=out/(name+'.partial')
            model.save_pretrained(staging,save_embedding_layers=False)
            torch.save(optim.state_dict(),staging/'optimizer.pt')
            peak=max(peak,torch.cuda.max_memory_allocated()/2**30)
            metrics=dict(stage=stage,step=step,loss=loss.item(),grad_norm=norm,tokens=consumed,answer_or_next_tokens=supervised,reference_tokens=reference_tokens,seconds=elapsed(),chain_seconds=chain_parent+elapsed(),peak_gib=peak,fingerprint=fingerprint(model),parent=initial['fingerprint'] if initial else None,snapshot=name)
            (staging/'metrics.json').write_text(json.dumps(metrics,indent=2))
            staging.rename(out/name)
            print(metrics,flush=True)
        else:
            print(step,loss.item(),norm,flush=True)
    if smoke:
        model.eval()
        with torch.no_grad(), torch.autocast("cuda",dtype=torch.bfloat16):
            x=tok(prompt(tok,'计算 3 + 4，只回答整数。'),return_tensors='pt').to('cuda')
            output=model.generate(**x,max_new_tokens=6,do_sample=False)
            print('smoke inference',tok.decode(output[0,x.input_ids.shape[1]:]),flush=True)
    metrics=json.loads((sorted(out.glob('step-[0-9][0-9][0-9][0-9]'))[-1]/'metrics.json').read_text())
    metrics['seconds']=elapsed()
    metrics['chain_seconds']=chain_parent+elapsed()
    write_json(done,metrics)
if __name__=='__main__':
    p=argparse.ArgumentParser()
    p.add_argument('stage',choices=['cpt','sft','cpt_sft','dpo','public_sft','npc_sft'])
    p.add_argument('--smoke',action='store_true')
    args=p.parse_args()
    folder=ROOT/'checkpoints'/(('smoke_' if args.smoke else '')+args.stage)
    folder.mkdir(exist_ok=True)
    with (folder/'.writer.lock').open('a') as writer:
        fcntl.flock(writer,fcntl.LOCK_EX)
        run(args.stage,args.smoke)
