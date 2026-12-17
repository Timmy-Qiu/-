"""Compare item-weighted token NLL for held-out development text using one tokenizer."""
import argparse,collections,json,math
import numpy as np,torch
from pathlib import Path
from peft import PeftModel
from transformers import AutoTokenizer,BitsAndBytesConfig,Qwen3_5ForConditionalGeneration
from laws import W,sha
from pack import digest
def texts():
    from zipfile import ZipFile
    import io,csv
    sources=collections.defaultdict(list)
    for line in (W/'processed/laws_dev.jsonl').open():
        r=json.loads(line);sources['法规'].append((r['id'],r['text']))
    for line in (W/'splits/source_groups.jsonl').open():
        r=json.loads(line)
        if r['source']=='cases' and r['split']=='dev':sources['裁判理由'].append((r['id'],r['answer']))
    with ZipFile(W/'raw/cmmlu/cmmlu.zip') as z:
        for p in z.namelist():
            if p.startswith('dev/') and p.endswith('.csv') and 'law' not in p and 'jurisprudence' not in p:
                for j,r in enumerate(csv.DictReader(io.StringIO(z.read(p).decode('utf-8-sig')))):
                    sources['通用试题文本'].append((f'{p}-{j}',r['Question']+'\n'+'\n'.join(r[c] for c in 'ABCD')))
    return {s:sorted(v,key=lambda r:sha('7/ppl/'+r[0]))[:48] for s,v in sources.items()}
def main():
    p=argparse.ArgumentParser();p.add_argument('--scale',required=True);p.add_argument('--parent',default='base');p.add_argument('--stage',default='base');args=p.parse_args()
    root=next((W.parent/args.scale/'models').glob('Qwen*'));tok=AutoTokenizer.from_pretrained(root,local_files_only=True)
    q=BitsAndBytesConfig(load_in_4bit=True,bnb_4bit_quant_type='nf4',bnb_4bit_use_double_quant=True,bnb_4bit_compute_dtype=torch.bfloat16)
    m=Qwen3_5ForConditionalGeneration.from_pretrained(root,quantization_config=q,dtype=torch.bfloat16,device_map={'':0},local_files_only=True)
    if args.parent!='base':m=PeftModel.from_pretrained(m,args.parent,is_trainable=False)
    m.eval();result={}
    with torch.inference_mode():
        for source,rows in texts().items():
            n=0;total=0;items=[]
            for id,text in rows:
                ids=tok.encode(text,add_special_tokens=False)[:2047]+[tok.eos_token_id]
                if len(ids)<2:continue
                x=torch.tensor([ids],device='cuda')
                v=m(input_ids=x,labels=x,use_cache=False).loss.item();t=len(ids)-1
                assert math.isfinite(v);total+=t*v;n+=t;items.append(dict(id=sha(id),targets=t,nll=v))
            result[source]=dict(items=items,n=len(items),targets=n,nll=total/n,ppl=math.exp(total/n))
    out=W/'results/ppl'/args.scale;out.mkdir(exist_ok=True,parents=True)
    model_hash=digest(W/f'manifests/{args.scale}.weights.json') if args.parent=='base' else digest(Path(args.parent)/'adapter_model.safetensors')
    temporary=out/f'{args.stage}.tmp'
    temporary.write_text(json.dumps(dict(model_hash=model_hash,tokenizer_sha256=digest(root/'tokenizer.json'),sources=result),ensure_ascii=False,indent=2))
    temporary.replace(out/f'{args.stage}.json')
if __name__=='__main__':main()
