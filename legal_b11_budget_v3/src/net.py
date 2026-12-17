from common import *
import torch,random,math,numpy as np
from transformers import Qwen3_5ForConditionalGeneration,AutoTokenizer,BitsAndBytesConfig
from peft import PeftModel,LoraConfig,prepare_model_for_kbit_training,get_peft_model
def sync():
    torch.cuda.synchronize()
    return time.monotonic()
def seed_all(seed):
    torch.manual_seed(seed);np.random.seed(seed);random.seed(seed)
def load(s,adapter=None,training=False):
    assert os.environ.get('CUDA_VISIBLE_DEVICES','').startswith('GPU-') and torch.cuda.device_count()==1
    assert 'RTX 6000D' in torch.cuda.get_device_name(0)
    free=int(os.environ['B11V3_FREE'])
    total=torch.cuda.get_device_properties(0).total_memory
    torch.cuda.set_per_process_memory_fraction(min(.97,(free-2048)*2**20/total),0)
    b=model(s)
    t=AutoTokenizer.from_pretrained(b,local_files_only=True)
    t.padding_side='left'
    q=BitsAndBytesConfig(load_in_4bit=True,bnb_4bit_quant_type='nf4',bnb_4bit_use_double_quant=True,bnb_4bit_compute_dtype=torch.bfloat16)
    m=Qwen3_5ForConditionalGeneration.from_pretrained(b,quantization_config=q,dtype=torch.bfloat16,device_map={'':0},local_files_only=True)
    assert m.is_loaded_in_4bit
    if training:m=prepare_model_for_kbit_training(m,use_gradient_checkpointing=True,gradient_checkpointing_kwargs={'use_reentrant':False})
    if adapter:m=PeftModel.from_pretrained(m,str(adapter),is_trainable=training)
    elif training:m=get_peft_model(m,LoraConfig(r=8,lora_alpha=16,lora_dropout=.05,target_modules=r'.*language_model.*self_attn\.(q_proj|v_proj)',task_type='CAUSAL_LM'))
    if not training:m.requires_grad_(False)
    m.eval()
    return t,m
def tensor(x):return torch.as_tensor(x,dtype=torch.long,device='cuda').view(1,-1)
def params(m):
    names=[n for n,p in m.named_parameters() if p.requires_grad]
    assert names and all(re.search(r'language_model.*self_attn\.(q_proj|v_proj)\.lora_[AB]\.default\.weight$',n) and 'visual' not in n for n in names),names[:3]
    return [p for p in m.parameters() if p.requires_grad]
def stamp(m,name='default'):
    h=hashlib.sha256();n=0
    for k,p in m.named_parameters():
        if 'lora_' in k and f'.{name}.' in k:
            h.update(p.detach().float().cpu().numpy().tobytes());n+=1
    assert n
    return h.hexdigest()
def lm_loss(m,seq,n):
    assert 0<n<len(seq)<=2048
    x=tensor(seq)
    with torch.autocast('cuda',dtype=torch.bfloat16):
        logits=m(input_ids=x,use_cache=False,logits_to_keep=n+1).logits[0,:-1]
        return torch.nn.functional.cross_entropy(logits.float(),x[0,-n:])
def lm_update(m,batch):
    m.train()
    den=sum(r['n'] for r in batch);loss=0.
    for r in batch:
        v=lm_loss(m,r['ids'],r['n'])*(r['n']/den)
        assert torch.isfinite(v);v.backward();loss+=v.item()
    return dict(loss=loss,inputs=sum(len(r['ids']) for r in batch),targets=den,generated=0,reference_tokens=0)
def lp(m,x,n):
    logits=m(input_ids=x,use_cache=False,logits_to_keep=n+1).logits[:,:-1]
    return torch.log_softmax(logits.float(),-1).gather(2,x[:,-n:,None]).squeeze(-1)
def grpo(m,t,batch):
    from citation_v2 import reward
    m.eval()
    stats=[];nref=0;ref_s=0.;inputs=0;generated=0;sample_s=0.
    for r in batch:
        x=tensor(r['x']);inputs+=x.numel()
        with torch.no_grad():
            start=sync()
            gen=m.generate(input_ids=x,attention_mask=torch.ones_like(x),do_sample=True,temperature=.8,top_k=0,top_p=1.,max_new_tokens=96,num_return_sequences=4,pad_token_id=t.pad_token_id,use_cache=True)
            sample_s+=sync()-start
            n=gen.shape[1]-x.numel();assert 0<n<=96 and len(gen)==4
            y=gen[:,-n:];stop=torch.isin(y,tensor(m.generation_config.eos_token_id))
            length=(stop.long().cumsum(1)-stop.long()).eq(0).sum(1).tolist()
            generated+=sum(length)
            answers=[t.decode(a[:k],skip_special_tokens=True) for a,k in zip(y,length)]
            scores=torch.tensor([reward(r['task'],a,r['gold']) for a in answers],device='cuda',dtype=torch.float32)
            adv=(scores-scores.mean())/(scores.std(unbiased=False)+1.e-4)
            start=sync();m.set_adapter('reference',inference_mode=True)
            ref=lp(m,gen,n);nref+=gen.numel()
            m.set_adapter('default');params(m);ref_s+=sync()-start
        # In eval mode PEFT dropout must stay off. Only activate the decoder
        # wrapper's non-reentrant checkpoint path for 27B policy gradients.
        blocks=[]
        if m.config.text_config.hidden_size==5120:
            blocks=[block for block in m.modules() if block.__class__.__name__=='Qwen3_5DecoderLayer']
            assert len(blocks)==64 and all(block.gradient_checkpointing for block in blocks)
            for block in blocks:block.training=True
            assert not any(v.training for v in m.modules() if isinstance(v,torch.nn.Dropout))
        losses=[];kls=[]
        for j,k in enumerate(length):
            # One on-policy update, no intervening optimizer step or dropout.
            logp=lp(m,gen[j:j+1,:x.numel()+k],k)[0];old=logp.detach()
            ratio=(logp-old).exp();diff=ref[j,:k]-logp
            kl=diff.exp()-diff-1
            obj=torch.minimum(ratio*adv[j],ratio.clamp(.8,1.2)*adv[j])
            loss=(.04*kl-obj).mean()
            assert torch.isfinite(loss);(loss/(4*len(batch))).backward()
            losses.append(loss.item());kls.append(kl.mean().item())
        for block in blocks:block.training=False
        stats.append(dict(id=r['id'],task=r['task'],scores=scores.tolist(),lengths=length,loss=sum(losses)/4,kl=sum(kls)/4,reward=scores.mean().item(),uniform=float(scores.max()==scores.min())))
    return dict(inputs=inputs,targets=0,generated=generated,reference_tokens=nref,reference_seconds=ref_s,sampling_seconds=sample_s,groups=stats,**{k:sum(r[k] for r in stats)/len(batch) for k in ['loss','reward','uniform','kl']})
