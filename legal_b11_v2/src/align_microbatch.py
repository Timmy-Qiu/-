"""Single-GPU offline DPO and group-relative on-policy reinforcement learning."""
import argparse,collections,hashlib,json,math,os,random,time
from pathlib import Path
import numpy as np
import torch
import torch.nn.functional as F
from peft import PeftModel,prepare_model_for_kbit_training
from transformers import AutoTokenizer,BitsAndBytesConfig,Qwen3_5ForConditionalGeneration,get_cosine_schedule_with_warmup
from pack import W,digest
from prepare import SYS
from citation_v2 import citation,reward
from train_lm import atomic_json,fingerprint

def token_lp(logits,ids):
    return F.log_softmax(logits.float(),dim=-1).gather(-1,ids.unsqueeze(-1)).squeeze(-1)
def dpo_objective(chosen,rejected,ref_chosen,ref_rejected,beta=.1):
    margin=beta*((chosen-rejected)-(ref_chosen-ref_rejected));return -F.logsigmoid(margin),margin
def relative(rewards):
    return (rewards-rewards.mean())/(rewards.std(unbiased=False)+1.e-4)
def group_loss(logp,old,ref,advantages,mask,beta=.04):
    ratio=torch.exp(logp-old);objective=torch.minimum(ratio*advantages[:,None],ratio.clamp(.8,1.2)*advantages[:,None])
    diff=ref-logp;kl=diff.exp()-diff-1.
    return (((-objective+beta*kl)*mask).sum(1)/mask.sum(1).clamp_min(1)).mean(),(kl*mask).sum()/mask.sum().clamp_min(1)
def main():
    a=argparse.ArgumentParser();a.add_argument('--stage',choices=['dpo','grpo','dpo_grpo','sft_grpo'],required=True);a.add_argument('--parent',type=Path,required=True);a.add_argument('--scale',required=True);a.add_argument('--seed',type=int,default=7);a.add_argument('--smoke',action='store_true');args=a.parse_args()
    is_dpo=args.stage=='dpo';source=W/'splits'/('dpo2k_with_cases.jsonl' if is_dpo else 'train_grpo.jsonl')
    bound=json.loads((W/'manifests'/('preference_freeze.json' if is_dpo else 'freeze.json')).read_text())['files'][source.name];assert digest(source)==bound
    lineage=dict(stage=args.stage,scale=args.scale,seed=args.seed,parent=str(args.parent),parent_hash=digest(args.parent/'adapter_model.safetensors'),data=bound,code=digest(Path(__file__)),reward_code=digest(W/'src/reward.py'),smoke=args.smoke,beta=.1 if is_dpo else .04,lr=5e-6)
    lineage['policy_microbatch']=1
    lineage['citation_code']=digest(W/'src/citation_v2.py');lineage['alias_hash']=digest(W/'configs/legal_aliases.json')
    if is_dpo:lineage['dev_hash']=digest(W/'splits/preference_dev.jsonl')
    key=hashlib.sha256(json.dumps(lineage,sort_keys=True).encode()).hexdigest()[:16]
    out=W/('benchmark' if args.smoke else 'checkpoints')/args.scale/args.stage/key;out.mkdir(parents=True,exist_ok=True)
    if (out/'complete.json').exists():
        c=json.loads((out/'complete.json').read_text());assert digest(out/c['last']/'adapter_model.safetensors')==c['sha256'];return
    atomic_json(out/'parent.json',lineage)
    base=next((W.parent/args.scale/'models').glob('Qwen*'))
    tok=AutoTokenizer.from_pretrained(base,local_files_only=True);torch.manual_seed(args.seed);np.random.seed(args.seed);random.seed(args.seed)
    quant=BitsAndBytesConfig(load_in_4bit=True,bnb_4bit_quant_type='nf4',bnb_4bit_use_double_quant=True,bnb_4bit_compute_dtype=torch.bfloat16)
    b=Qwen3_5ForConditionalGeneration.from_pretrained(base,device_map={'':0},quantization_config=quant,dtype=torch.bfloat16,local_files_only=True)
    b=prepare_model_for_kbit_training(b,use_gradient_checkpointing=True,gradient_checkpointing_kwargs={'use_reentrant':False})
    m=PeftModel.from_pretrained(b,args.parent,is_trainable=True)
    m.load_adapter(args.parent,adapter_name='reference',is_trainable=False)
    m.set_adapter('default');m.eval()
    params=[p for p in m.parameters() if p.requires_grad]
    assert params and all('default' in n for n,p in m.named_parameters() if p.requires_grad)
    examples=[]
    for l in source.open():
        r=json.loads(l)
        prompt=tok.apply_chat_template([dict(role='system',content=SYS),dict(role='user',content=r['prompt'])],tokenize=False,add_generation_prompt=True,enable_thinking=False)
        x=tok.encode(prompt,add_special_tokens=False)
        answers=[tok.encode(r[k],add_special_tokens=False)+[tok.convert_tokens_to_ids('<|im_end|>')] for k in ('chosen','rejected')] if is_dpo else []
        if len(x)+max(map(len,answers),default=96)<=2048:examples.append((r,x,answers))
    if args.smoke:
        examples=examples[:3] if is_dpo else [e for e in examples if e[0]['task']=='choice'][:12]
    acc=(1 if args.smoke else 16) if is_dpo else 4;steps=math.ceil(len(examples)/acc);assert steps
    opt=torch.optim.AdamW(params,lr=5e-6,weight_decay=0.);sch=get_cosine_schedule_with_warmup(opt,0 if args.smoke else math.ceil(steps*.03),steps)
    x0=torch.tensor([examples[0][1][-48:]],device='cuda')
    with torch.no_grad():
        m.set_adapter('reference');ref_logits=m(input_ids=x0,use_cache=False).logits[:,-1].float().detach().clone()
        m.set_adapter('default');delta=(m(input_ids=x0,use_cache=False).logits[:,-1].float()-ref_logits).abs().max().item()
    assert delta<1.e-4;before=fingerprint(m);start=0
    last=out/'last.json'
    if last.exists():
        loc=out/json.loads(last.read_text())['dir'];state=torch.load(loc/'training.pt',map_location='cpu',weights_only=False)
        from safetensors.torch import load_file
        from peft import set_peft_model_state_dict
        set_peft_model_state_dict(m,load_file(str(loc/'adapter_model.safetensors')),adapter_name='default')
        opt.load_state_dict(state['optimizer']);sch.load_state_dict(state['scheduler']);start=state['step'];random.setstate(state['python_rng']);np.random.set_state(state['numpy_rng']);torch.set_rng_state(state['cpu_rng']);torch.cuda.set_rng_state(state['gpu_rng'])
    def lp(seq,n):
        # Only materialize response positions; ignore padding when reducing.
        logits=m(input_ids=seq,use_cache=False,logits_to_keep=n+1).logits[:,:-1]
        return token_lp(logits,seq[:,-n:])
    dev_pairs=[]
    if is_dpo:
        for l in (W/'splits/preference_dev.jsonl').open():
            item=json.loads(l)
            prefix=tok.apply_chat_template([dict(role='system',content=SYS),dict(role='user',content=item['prompt'])],tokenize=False,add_generation_prompt=True,enable_thinking=False)
            ids=tok.encode(prefix,add_special_tokens=False)
            answers=[tok.encode(item[k],add_special_tokens=False)+[tok.convert_tokens_to_ids('<|im_end|>')] for k in ('chosen','rejected')]
            if len(ids)+max(map(len,answers))<=2048:dev_pairs.append((ids,answers))
            if len(dev_pairs)>=(2 if args.smoke else 64):break
    @torch.no_grad()
    def preference_eval():
        margins=[];raw=[]
        for prefix,answers in dev_pairs:
            seqs=[torch.tensor([prefix+y],device='cuda') for y in answers]
            m.set_adapter('reference');ref=[lp(s,len(y)).sum() for s,y in zip(seqs,answers)]
            m.set_adapter('default');policy=[lp(s,len(y)).sum() for s,y in zip(seqs,answers)]
            margins.append(dpo_objective(*policy,*ref)[1].item());raw.append((policy[0]-policy[1]).item())
        return dict(dev_preference_n=len(raw),dev_win_rate=float(np.mean(np.asarray(raw)>0)),dev_margin=float(np.mean(margins)))
    def event(row):
        print(json.dumps(row),flush=True)
        with (out/'events.jsonl').open('a') as f:f.write(json.dumps(row)+'\n')
    event(dict(start=start,parent_logit_max_abs_diff=delta,physical_gpu=os.environ['CUDA_VISIBLE_DEVICES'],parameters=sum(p.numel() for p in params),prompts=len(examples),steps=steps))
    name=f'step-{steps:06d}';dest=out/name
    for step in range(start+1,steps+1):
        opt.zero_grad(set_to_none=True);batch=examples[(step-1)*acc:step*acc];stats=collections.defaultdict(list);t=time.monotonic()
        for r,x,answers in batch:
            if is_dpo:
                seqs=[torch.tensor([x+y],device='cuda') for y in answers]
                with torch.no_grad():
                    m.set_adapter('reference');ref=[lp(s,len(y)).sum() for s,y in zip(seqs,answers)]
                m.set_adapter('default');policy=[lp(s,len(y)).sum() for s,y in zip(seqs,answers)]
                loss,margin=dpo_objective(*policy,*ref);stats['margin'].append(margin.item())
            else:
                prefix=torch.tensor([x],device='cuda');m.set_adapter('default')
                with torch.no_grad():
                    gen=m.generate(input_ids=prefix,attention_mask=torch.ones_like(prefix),max_new_tokens=96,do_sample=True,temperature=.8,top_p=1.,top_k=0,num_return_sequences=4,pad_token_id=tok.pad_token_id,use_cache=True)
                    n=gen.shape[1]-len(x);assert n>0
                    generated=gen[:,-n:];stop=generated.eq(tok.eos_token_id)|generated.eq(tok.convert_tokens_to_ids('<|im_end|>'))
                    mask=(stop.long().cumsum(1)-stop.long()).eq(0).float()
                    replies=tok.batch_decode(generated,skip_special_tokens=True)
                    rewards=torch.tensor([reward(r['task'],s,r['gold']) for s in replies],device='cuda')
                    for reply,score in zip(replies,rewards.tolist()):
                        if r['task']=='citation':
                            parsed=citation(reply)
                            stats['citation_format'].append(float(parsed is not None))
                            stats['citation_exact'].append(float(parsed is not None and parsed in {citation(v) for v in r['gold']}))
                        elif r['task']=='joint':
                            try:valid=isinstance(json.loads(reply),dict)
                            except (TypeError,ValueError):valid=False
                            stats['joint_json'].append(float(valid))
                        stats['empty_reply'].append(float(not reply.strip()))
                    old=lp(gen,n);m.set_adapter('reference');ref=lp(gen,n)
                m.set_adapter('default')
                advantages=relative(rewards)
                kl_sum=torch.zeros((),device='cuda');loss_sum=torch.zeros_like(kl_sum)
                for i in range(len(gen)):
                    policy=lp(gen[i:i+1],n)
                    loss,kl=group_loss(policy,old[i:i+1],ref[i:i+1],advantages[i:i+1],mask[i:i+1])
                    assert torch.isfinite(loss)
                    (loss/(len(gen)*len(batch))).backward()
                    loss_sum+=loss.detach()/len(gen)
                    kl_sum+=kl.detach()*mask[i].sum()
                stats['reward'].append(rewards.mean().item());stats['variance'].append(rewards.var(unbiased=False).item());stats['uniform'].append(float(rewards.max()==rewards.min()));stats['kl'].append((kl_sum/mask.sum().clamp_min(1)).item());stats['length'].append(mask.sum(1).mean().item())
                stats['loss'].append(loss_sum.item())
                continue
            assert torch.isfinite(loss);(loss/len(batch)).backward();stats['loss'].append(loss.item())
        grad=torch.nn.utils.clip_grad_norm_(params,1,error_if_nonfinite=True);opt.step();sch.step()
        event(dict(step=step,grad=float(grad),peak_gib=torch.cuda.max_memory_allocated()/2**30,seconds=time.monotonic()-t,**{k:float(np.mean(v)) for k,v in stats.items()}))
        if step%max(1,min(100,steps//10))==0 or step==steps:
            if is_dpo:event(dict(step=step,**preference_eval()))
            name=f'step-{step:06d}';dest=out/name
            m.save_pretrained(dest,selected_adapters=['default'],save_embedding_layers=False);tok.save_pretrained(dest)
            torch.save(dict(step=step,optimizer=opt.state_dict(),scheduler=sch.state_dict(),cpu_rng=torch.get_rng_state(),gpu_rng=torch.cuda.get_rng_state(),python_rng=random.getstate(),numpy_rng=np.random.get_state(),cursor=min(step*acc,len(examples))),dest/'training.pt');atomic_json(last,dict(dir=name,step=step))
    assert fingerprint(m)!=before, 'no adapter change; inspect uniform reward groups'
    assert digest(args.parent/'adapter_model.safetensors')==lineage['parent_hash']
    atomic_json(out/'complete.json',dict(steps=steps,last=name,sha256=digest(dest/'adapter_model.safetensors')))
if __name__=='__main__':main()
