import argparse,collections,json
from transformers import AutoTokenizer
from pack import W,digest
from unify import records
def encode(tok,messages):
    turns=messages[:-1];answer=messages[-1]['content']
    pref=tok.apply_chat_template(turns,tokenize=False,add_generation_prompt=True,enable_thinking=False)
    # Qwen templates may insert empty thinking blocks on generation prompts.
    answer_ids=tok.encode(answer,add_special_tokens=False)
    eos=tok.convert_tokens_to_ids('<|im_end|>')
    prefix_ids=tok.encode(pref,add_special_tokens=False)
    ids=prefix_ids+answer_ids+[eos]
    labels=[-100]*len(prefix_ids)+answer_ids+[eos]
    assert ids[-1]==tok.eos_token_id or tok.decode([eos])=='<|im_end|>'
    assert len(ids)==len(labels) and answer_ids and tok.decode(answer_ids,skip_special_tokens=False)==answer
    return ids,labels
def main():
    a=argparse.ArgumentParser();a.add_argument('--scale',required=True);args=a.parse_args()
    tok=AutoTokenizer.from_pretrained(next((W.parent/args.scale/'models').glob('Qwen*')),local_files_only=True)
    out=W/'processed'/args.scale;out.mkdir(exist_ok=True)
    frozen=json.loads((W/'manifests/freeze.json').read_text())['files']
    for recipe,src in [('mix20k','train_sft.jsonl'),('disc2k','disc2k.jsonl'),('disc500','disc500.jsonl')]:
        meta={}
        for split,file in [('train',src),('dev','dev.jsonl')]:
            p=W/'splits'/file;assert digest(p)==frozen[file]
            target=out/f'{recipe}_{split}.jsonl';tmp=target.with_suffix('.part');counts=collections.Counter()
            with tmp.open('w') as f:
                for r in records(p):
                    if recipe.startswith('disc') and r['source']!='disc':continue
                    ids,labels=encode(tok,r['messages'])
                    if len(ids)>2048:counts['excluded_overlength']+=1;continue
                    counts['accepted']+=1;counts['effective_targets']+=sum(y!=-100 for y in labels)
                    f.write(json.dumps(dict(id=r['id'],group_id=r['group_id'],ids=ids,labels=labels),separators=(',',':'))+'\n')
            tmp.replace(target)
            meta[split]=dict(sha256=digest(target),source_sha256=digest(p),**counts)
        (out/f'{recipe}_freeze.json').write_text(json.dumps(meta,indent=2))
if __name__=='__main__':main()
