import collections,json
from transformers import AutoTokenizer
from pack import W,digest
from unify import records
def main():
    model=next((W.parent/'test2/models').glob('Qwen*'));tok=AutoTokenizer.from_pretrained(model,local_files_only=True)
    eos=tok.convert_tokens_to_ids('<|im_end|>');pool={r['id']:r for r in records(W/'splits/train_sft.jsonl')}
    src=W/'processed/test2/mix20k_train.jsonl';file_hash=digest(src);assert file_hash==digest(W/'processed/test3/mix20k_train.jsonl')
    checked=targets=canon=0
    for r in records(src):
        ids=r['ids'];labels=r['labels']
        assert 0<len(ids)==len(labels)<=2048 and labels[-1]==eos
        boundary=next(i for i,v in enumerate(labels) if v!=-100)
        assert all(v==-100 for v in labels[:boundary]) and labels[boundary:]==ids[boundary:] and boundary>0
        assert tok.decode(ids[boundary:-1],skip_special_tokens=False)==pool[r['id']]['messages'][-1]['content']
        if checked%128==0:
            gen=tok.apply_chat_template(pool[r['id']]['messages'][:-1],tokenize=False,add_generation_prompt=True,enable_thinking=False)
            assert tok.encode(gen,add_special_tokens=False)==ids[:boundary];canon+=1
        targets+=len(ids)-boundary;checked+=1
    (W/'manifests/sft_mask_audit.json').write_text(json.dumps(dict(accepted=checked,supervised_tokens=targets,exact_template_prefix_checks=canon,answer_decode_checks=checked,identical_input_and_label_stream_both_scales=True,sha256=file_hash),indent=2))
if __name__=='__main__':main()
