"""Independent short 27B QLoRA throughput probe; outputs are benchmark-only."""
import gc,hashlib,json,os,shutil,subprocess,time
from pathlib import Path
RUN=Path('/projects/qty/legal_b11_v2')
PROJECT=RUN.parent
TOTAL_START=time.monotonic()
RUN.joinpath('benchmark').mkdir(exist_ok=True)
cache=RUN/'cache/triton'
cache.mkdir(parents=True,exist_ok=True)
os.environ['TRITON_CACHE_DIR']=str(cache)
os.environ['XDG_CACHE_HOME']=str(RUN/'cache')
os.environ['HF_HOME']=str(RUN/'cache/hf')
os.environ['HF_HUB_OFFLINE']='1'
os.environ['TOKENIZERS_PARALLELISM']='false'
os.environ['PYTHONDONTWRITEBYTECODE']='1'
import torch
from peft import LoraConfig,get_peft_model,prepare_model_for_kbit_training
from transformers import AutoTokenizer,Qwen3_5ForConditionalGeneration,BitsAndBytesConfig

def dump(obj):
    (RUN/'benchmark/speed.json').write_text(json.dumps(obj,ensure_ascii=False,indent=2)+'\n')
def fingerprint(model):
    h=hashlib.sha256()
    for name,p in model.named_parameters():
        if p.requires_grad:h.update(name.encode());h.update(p.detach().float().cpu().numpy().tobytes())
    return h.hexdigest()
def gpu():
    return subprocess.check_output(['nvidia-smi','--query-gpu=index,name,memory.free,utilization.gpu','--format=csv'],text=True)

assert (RUN/'manifests/test2.weights.json').exists()
physical=os.environ['CUDA_VISIBLE_DEVICES']
free=subprocess.check_output(['nvidia-smi',f'--id={physical}','--query-gpu=memory.free','--format=csv,noheader,nounits'],text=True)
assert int(free.strip())>=61440,'Not enough free GPU memory for safe short probe'
torch.manual_seed(7)
tok=AutoTokenizer.from_pretrained(PROJECT/'test2/models/Qwen3.5-0.8B',local_files_only=True)
stream=[]
for line in (PROJECT/'cpt_fulltext_v1/data/train.jsonl').open():
    q=json.loads(line)
    stream.extend(tok.encode(q['text'],add_special_tokens=False)+[tok.eos_token_id])
    if len(stream)>=100000:break
assert len(stream)>40000
quant=BitsAndBytesConfig(load_in_4bit=True,bnb_4bit_quant_type='nf4',bnb_4bit_use_double_quant=True,bnb_4bit_compute_dtype=torch.bfloat16)
start=time.monotonic()
base=Qwen3_5ForConditionalGeneration.from_pretrained(PROJECT/'test2/models/Qwen3.5-0.8B',quantization_config=quant,dtype=torch.bfloat16,device_map={'':0},local_files_only=True)
base=prepare_model_for_kbit_training(base,use_gradient_checkpointing=True,gradient_checkpointing_kwargs={'use_reentrant':False})
model=get_peft_model(base,LoraConfig(r=8,lora_alpha=16,lora_dropout=0.05,target_modules=r'.*language_model.*self_attn\.(q_proj|v_proj)',task_type='CAUSAL_LM'))
model.config.use_cache=False
model.train()
load_seconds=time.monotonic()-start
report=dict(model='Qwen3.5-0.8B',physical_gpu=physical,gpu_before=gpu(),quantization='NF4 double quant, BF16 compute',lora=dict(rank=8,alpha=16,target_modules=['q_proj','v_proj']),microbatch=1,gradient_accumulation=2,lr=1e-4,load_and_prepare_seconds=load_seconds,trainable_parameters=sum(p.numel() for p in model.parameters() if p.requires_grad),warmup_steps=2,measured_steps_requested=1,runs=[],warning='Benchmark-only updates: not a formal CPT checkpoint. Source experiment untouched. Full packed input sequences separated by EOS; causal attention can cross document boundaries. Single GPU on shared host, no dedicated reservation.')
before=fingerprint(model)
for length in (2048,):
    optimizer=torch.optim.AdamW((p for p in model.parameters() if p.requires_grad),lr=1e-4)
    torch.cuda.empty_cache();torch.cuda.reset_peak_memory_stats()
    steps=[];offset=0
    for step in range(3):
        torch.cuda.synchronize();begin=time.monotonic();optimizer.zero_grad()
        losses=[]
        for micro in range(2):
            ids=stream[offset:offset+length];offset+=length
            x=torch.tensor([ids],device='cuda')
            with torch.autocast('cuda',dtype=torch.bfloat16):loss=model(input_ids=x,labels=x.clone(),use_cache=False).loss
            assert torch.isfinite(loss),'Nonfinite CPT loss'
            losses.append(loss.item());(loss/2).backward()
        grad=torch.nn.utils.clip_grad_norm_(model.parameters(),1.,error_if_nonfinite=True)
        assert torch.isfinite(grad) and grad>0,'Invalid/no gradients'
        optimizer.step();torch.cuda.synchronize()
        elapsed=time.monotonic()-begin
        record=dict(step=step+1,warmup=step<2,seconds=elapsed,input_tokens=2*length,causal_targets=2*(length-1),loss=sum(losses)/2,grad_norm=float(grad))
        steps.append(record);print(json.dumps(dict(length=length,**record)),flush=True)
    measured=steps[2:]
    seconds=sum(r['seconds'] for r in measured);tokens=sum(r['input_tokens'] for r in measured)
    report['runs'].append(dict(length=length,steps=steps,measured_seconds=seconds,input_tokens=tokens,tokens_per_second=tokens/seconds,causal_targets_per_second=sum(r['causal_targets'] for r in measured)/seconds,peak_allocated_gib=torch.cuda.max_memory_allocated()/2**30,peak_reserved_gib=torch.cuda.max_memory_reserved()/2**30,warmup_seconds=sum(r['seconds'] for r in steps[:2])))
    dump(report)
    del optimizer;gc.collect()
after=fingerprint(model)
assert before!=after,'Adapter weights did not change'
report.update(adapter_fingerprint_before=before,adapter_fingerprint_after=after,weights_updated=True,gpu_after=gpu())
save_at=time.monotonic()
model.save_pretrained(RUN/'benchmark/benchmark_only_adapter',save_embedding_layers=False)
report['adapter_save_seconds']=time.monotonic()-save_at
report['process_seconds']=time.monotonic()-TOTAL_START
dump(report)
print(json.dumps(report,ensure_ascii=False,indent=2),flush=True)
