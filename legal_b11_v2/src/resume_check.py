"""Check CPU data hashes and replay sampled dev logits after adapter save/load."""
import argparse,json,os,shutil,tempfile
from pathlib import Path
import torch
from peft import PeftModel
from transformers import AutoTokenizer,BitsAndBytesConfig,Qwen3_5ForConditionalGeneration
from pack import W,digest
def main():
    a=argparse.ArgumentParser();a.add_argument('--scale',default='test2');a.add_argument('--parent',required=True,type=Path);args=a.parse_args()
    ck=args.parent;assert (ck/'training.pt').exists() and (ck/'adapter_model.safetensors').exists()
    data=W/'processed'/args.scale/'cpt_dev.npy'
    import numpy as np
    assert digest(data)==json.loads((data.parent/'cpt_freeze.json').read_text())['dev']['sha256']
    ids=torch.tensor(np.load(data)[:128],device='cuda').long()[None,:]
    q=BitsAndBytesConfig(load_in_4bit=True,bnb_4bit_quant_type='nf4',bnb_4bit_use_double_quant=True,bnb_4bit_compute_dtype=torch.bfloat16)
    root=next((W.parent/args.scale/'models').glob('Qwen*'));base=Qwen3_5ForConditionalGeneration.from_pretrained(root,local_files_only=True,dtype=torch.bfloat16,device_map={'':0},quantization_config=q)
    m=PeftModel.from_pretrained(base,ck,is_trainable=False).eval()
    with torch.inference_mode():a=m(input_ids=ids,use_cache=False).logits[:,-1].float().cpu()
    with tempfile.TemporaryDirectory(dir=W/'tmp') as d:
        new=Path(d)/'adapter';m.save_pretrained(new,save_embedding_layers=False)
        m.load_adapter(new,adapter_name='reload',is_trainable=False);m.set_adapter('reload');m.eval()
        with torch.inference_mode():b=m(input_ids=ids,use_cache=False).logits[:,-1].float().cpu()
    delta=(a-b).abs().max().item();assert delta<1e-4 and a.argmax()==b.argmax()
    state=torch.load(ck/'training.pt',map_location='cpu',weights_only=False)
    assert all(k in state for k in ('step','optimizer','scheduler','cpu_rng','gpu_rng'))
    out=W/'reports'/f'reload_{args.scale}_{ck.parent.name}.json';out.write_text(json.dumps(dict(parent=str(ck),adapter_sha256=digest(ck/'adapter_model.safetensors'),dev_sha256=digest(data),max_abs_logit_difference=delta,step=state['step'],same_argmax=True),indent=2))
if __name__=='__main__':main()
