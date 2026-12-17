"""Train packed legal CPT or answer-masked SFT and persist full optimizer state."""
import argparse,contextlib,hashlib,json,math,os,random,time
from pathlib import Path
import numpy as np
import torch,yaml
from peft import LoraConfig,PeftModel,get_peft_model,prepare_model_for_kbit_training
from transformers import AutoTokenizer,BitsAndBytesConfig,Qwen3_5ForConditionalGeneration,get_cosine_schedule_with_warmup
from pack import W,digest

def atomic_json(p,obj):
    t=p.with_suffix('.tmp');t.write_text(json.dumps(obj,ensure_ascii=False,indent=2));t.replace(p)
def fingerprint(model):
    h=hashlib.sha256()
    for name,t in model.named_parameters():
        if t.requires_grad:h.update(name.encode());h.update(t.detach().cpu().float().numpy().tobytes())
    return h.hexdigest()
def main():
    a=argparse.ArgumentParser()
    a.add_argument('--scale',choices=['test2','test3','test1'],required=True);a.add_argument('--stage',choices=['cpt','sft','cpt_sft','disc_sft'],required=True);a.add_argument('--seed',type=int,default=7)
    a.add_argument('--parent',default='base');a.add_argument('--recipe',default='mix20k');a.add_argument('--smoke',action='store_true');a.add_argument('--stop-after',type=int)
    args=a.parse_args();cfg=yaml.safe_load((W/'configs/main.yaml').read_text())
    data=W/'processed'/args.scale
    freeze=data/('cpt_freeze.json' if args.stage=='cpt' else f'{args.recipe}_freeze.json')
    meta=json.loads(freeze.read_text());base=next((W.parent/args.scale/'models').glob('Qwen*'))
    length=cfg['sequence_length'];acc=2 if args.smoke else cfg['gradient_accumulation']
    parent=Path(args.parent) if args.parent!='base' else None
    inputs={'scale':args.scale,'stage':args.stage,'seed':args.seed,'recipe':args.recipe,'smoke':args.smoke,'freeze':digest(freeze),'parent':digest(parent/'adapter_model.safetensors') if parent else digest(W/f'manifests/{args.scale}.weights.json'),'config':cfg,'code':digest(Path(__file__))}
    run_id=hashlib.sha256(json.dumps(inputs,sort_keys=True).encode()).hexdigest()[:16]
    out=W/('benchmark' if args.smoke else 'checkpoints')/args.scale/args.stage/run_id
    out.mkdir(parents=True,exist_ok=True)
    atomic_json(out/'parent.json',dict(**inputs,physical_gpu=os.environ['CUDA_VISIBLE_DEVICES'],logical_gpu=0,parent_path=str(parent or base)))
    train=[];dev=[]
    for split,dest in [('train',train),('dev',dev)]:
        if args.stage=='cpt':
            p=data/f'cpt_{split}.npy';assert digest(p)==meta[split]['sha256']
            arr=np.load(p,mmap_mode='r')
            for i in range(0,len(arr)-1,length):dest.append((arr[i:i+length],arr[i:i+length]))
        else:
            p=data/f'{args.recipe}_{split}.jsonl';assert digest(p)==meta[split]['sha256']
            for line in p.open():
                q=json.loads(line);dest.append((q['ids'],q['labels']))
    if args.smoke:train=train[:acc*3];dev=dev[:2]
    assert train and dev
    steps=math.ceil(len(train)/acc);interval=min(100,max(1,steps//10))
    complete=out/'complete.json'
    if complete.exists():
        c=json.loads(complete.read_text())
        if digest(out/c['best']/'adapter_model.safetensors')==c['best_sha256'] and c['steps']==steps:return
        raise ValueError('completed adapter hash mismatch')
    torch.manual_seed(args.seed);random.seed(args.seed);np.random.seed(args.seed)
    tok=AutoTokenizer.from_pretrained(base,local_files_only=True)
    q=BitsAndBytesConfig(load_in_4bit=True,bnb_4bit_quant_type='nf4',bnb_4bit_use_double_quant=True,bnb_4bit_compute_dtype=torch.bfloat16)
    m=Qwen3_5ForConditionalGeneration.from_pretrained(base,quantization_config=q,dtype=torch.bfloat16,device_map={'':0},local_files_only=True)
    m=prepare_model_for_kbit_training(m,use_gradient_checkpointing=True,gradient_checkpointing_kwargs={'use_reentrant':False})
    last=out/'last.json';ckpt=out/json.loads(last.read_text())['dir'] if last.exists() else None
    if ckpt or parent:m=PeftModel.from_pretrained(m,ckpt or parent,is_trainable=True)
    else:m=get_peft_model(m,LoraConfig(r=cfg['rank'],lora_alpha=cfg['alpha'],lora_dropout=cfg['dropout'],target_modules=r'.*language_model.*self_attn\.(q_proj|v_proj)',task_type='CAUSAL_LM'))
    m.config.use_cache=False
    params=[p for p in m.parameters() if p.requires_grad];assert params
    assert all('lora_' in n and 'visual' not in n for n,p in m.named_parameters() if p.requires_grad)
    opt=torch.optim.AdamW(params,lr=cfg['cpt_lr' if args.stage=='cpt' else 'sft_lr'],weight_decay=cfg['weight_decay'])
    sch=get_cosine_schedule_with_warmup(opt,num_warmup_steps=math.ceil(steps*cfg['warmup_ratio']),num_training_steps=steps)
    start=0;before=fingerprint(m);best=None;best_loss=math.inf;count=0
    if ckpt:
        state=torch.load(ckpt/'training.pt',map_location='cpu',weights_only=False)
        opt.load_state_dict(state['optimizer']);sch.load_state_dict(state['scheduler']);start=state['step'];count=state['count']
        torch.set_rng_state(state['cpu_rng']);torch.cuda.set_rng_state(state['gpu_rng']);random.setstate(state['python_rng']);np.random.set_state(state['numpy_rng'])
        best=state['best'];best_loss=state['best_loss'];before=state['initial']
    def loss(row):
        ids,labels=row
        x=torch.tensor(np.asarray(ids),device='cuda').long()[None,:]
        y=torch.tensor(np.asarray(labels),device='cuda').long()[None,:]
        n=int((y[:,1:]!=-100).sum());assert n>0
        with torch.autocast('cuda',dtype=torch.bfloat16):v=m(input_ids=x,labels=y,use_cache=False).loss
        assert torch.isfinite(v);return v,n
    def evaluate():
        m.eval();total=0;den=0
        with torch.inference_mode():
            for row in dev:
                v,n=loss(row);total+=v.item()*n;den+=n
        m.train();return total/den
    def log(event):
        print(json.dumps(event,ensure_ascii=False),flush=True)
        with (out/'events.jsonl').open('a') as f:f.write(json.dumps(event)+'\n')
    if start==0:log(dict(step=0,dev_nll=evaluate(),parameters=sum(p.numel() for p in params),steps=steps,run_id=run_id))
    m.train()
    for step in range(start+1,steps+1):
        t=time.perf_counter();batch=train[(step-1)*acc:step*acc];opt.zero_grad(set_to_none=True)
        den=sum(np.count_nonzero(np.asarray(y)[1:]!=-100) for _,y in batch);total=0
        for row in batch:
            v,n=loss(row);(v*(n/den)).backward();total+=v.item()*n
        grad=torch.nn.utils.clip_grad_norm_(params,1.,error_if_nonfinite=True);opt.step();sch.step();count+=int(den)
        event=dict(step=step,train_nll=total/den,tokens=count,grad=float(grad),seconds=time.perf_counter()-t,peak_gib=torch.cuda.max_memory_allocated()/2**30)
        if step%interval==0 or step==steps or step==args.stop_after:
            dev_loss=evaluate();event['dev_nll']=dev_loss
            name=f'step-{step:06d}';path=out/name;path.mkdir(exist_ok=True)
            if dev_loss<best_loss:best=name;best_loss=dev_loss
            m.save_pretrained(path,save_embedding_layers=False);tok.save_pretrained(path)
            torch.save(dict(step=step,count=count,best=best,best_loss=best_loss,initial=before,optimizer=opt.state_dict(),scheduler=sch.state_dict(),cpu_rng=torch.get_rng_state(),gpu_rng=torch.cuda.get_rng_state(),python_rng=random.getstate(),numpy_rng=np.random.get_state()),path/'training.pt')
            atomic_json(last,dict(dir=name,step=step));log(event)
            if step==args.stop_after and step<steps:return
        else:log(event)
    assert fingerprint(m)!=before
    atomic_json(complete,dict(steps=steps,targets=count,best=best,best_nll=best_loss,last=name,best_sha256=digest(out/best/'adapter_model.safetensors'),last_sha256=digest(path/'adapter_model.safetensors')))
if __name__=='__main__':main()
