"""Score fixed STARD options with unconstrained greedy citation generation."""
import argparse
import json
from pathlib import Path

import torch
from peft import PeftModel
from transformers import AutoTokenizer, BitsAndBytesConfig, Qwen3_5ForConditionalGeneration

from cail import redact
from eval_citation import citation, refs
from laws import W, sha
from pack import digest
from prediction_resume import verified_ids
from prepare import SYS
from train_lm import atomic_json
from unify import records
from variants import resolve


def run(scale, stage, split):
    root = W/'splits'/('fixed_control_'+split)
    manifest = json.loads((root/'manifest.json').read_text())
    for file, expected in manifest['files'].items():
        assert digest(root/file) == expected
    rows = list(records(root/'inputs.jsonl'))
    model_path = next((W.parent/scale/'models').glob('Qwen*'))
    parent = resolve(scale, stage) if stage != 'base' else None
    assert stage == 'base' or parent
    model_hash = digest(parent/'adapter_model.safetensors' if parent else W/f'manifests/{scale}.weights.json')
    if split == 'test':
        lock = json.loads((W/'configs/final_lock.json').read_text())
        assert model_hash == lock['model_hashes'][scale+'/'+stage]
        assert digest(Path(__file__)) == lock['code']['fixed_generate.py']
    run_id = sha(model_hash + digest(Path(__file__)) + digest(root/'manifest.json') + SYS)
    out = W/'results/fixed_control'/split/scale/stage/run_id[:16]
    out.mkdir(parents=True, exist_ok=True)
    fp = out/'predictions.jsonl'
    ids = {r['id'] for r in rows}
    done = verified_ids(fp, ids, model_hash)
    if ids != done:
        tok = AutoTokenizer.from_pretrained(model_path, local_files_only=True)
        quant = BitsAndBytesConfig(load_in_4bit=True,bnb_4bit_quant_type='nf4',bnb_4bit_use_double_quant=True,bnb_4bit_compute_dtype=torch.bfloat16)
        model = Qwen3_5ForConditionalGeneration.from_pretrained(model_path,quantization_config=quant,dtype=torch.bfloat16,device_map={'':0},local_files_only=True)
        if parent:
            model = PeftModel.from_pretrained(model,parent,is_trainable=False)
        model.eval()
        with fp.open('a', buffering=1) as output, torch.inference_mode():
            for row in rows:
                if row['id'] in done:
                    continue
                messages = [dict(role='system',content=SYS),dict(role='user',content='问题：'+row['question'])]
                prompt = tok.apply_chat_template(messages, tokenize=False, add_generation_prompt=True,enable_thinking=False)
                x = tok(prompt,return_tensors='pt',add_special_tokens=False).to('cuda')
                assert x.input_ids.shape[1] <= 4000
                y = model.generate(**x,do_sample=False,max_new_tokens=96,pad_token_id=tok.pad_token_id)
                answer = redact(tok.decode(y[0,x.input_ids.shape[1]:],skip_special_tokens=True)).strip()
                output.write(json.dumps(dict(id=row['id'],prediction=answer,model_hash=model_hash),ensure_ascii=False)+'\n')
    assert verified_ids(fp, ids, model_hash) == ids
    keys = {r['id']:citation(r['gold']) for r in records(root/'gold.jsonl')}
    assert keys.keys() == ids and None not in keys.values()
    correct = sum(refs(r['prediction']) == {keys[r['id']]} for r in records(fp))
    atomic_json(out/'complete.json',dict(n=len(ids),correct=correct,accuracy=correct/len(ids),
                                         source_count=manifest['source_count'],sha256=digest(fp),run_id=run_id))


if __name__ == '__main__':
    p = argparse.ArgumentParser()
    p.add_argument('--scale',required=True)
    p.add_argument('--stage',default='base')
    p.add_argument('--split',choices=['dev','test'],default='dev')
    args = p.parse_args()
    run(args.scale,args.stage,args.split)
