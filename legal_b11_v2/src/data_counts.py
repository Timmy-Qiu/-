"""Count actual tokens on normalized inputs, independently of supervised answer loss."""
import collections,csv,json
from pathlib import Path
from transformers import AutoTokenizer
from laws import W
from pack import digest
from unify import records
def main():
    model=next((W.parent/'test2/models').glob('Qwen*'));tok=AutoTokenizer.from_pretrained(model,local_files_only=True)
    counts=collections.defaultdict(lambda:[0,0]);pending=[]
    def flush():
        if not pending:return
        tokens=tok([s for _,s in pending],add_special_tokens=False,verbose=False)['input_ids']
        for (key,_),ids in zip(pending,tokens):counts[key][0]+=1;counts[key][1]+=len(ids)
        pending.clear()
    def add(key,text):
        pending.append((key,text))
        if len(pending)==32:flush()
    for source in ['source_groups','benchmark_test_inputs']:
        for r in records(W/f'splits/{source}.jsonl'):
            add((r['source'],r.get('split','test'),r['task']),r.get('text') or r['question'])
    for s in ['train','dev','test']:
        for r in records(W/f'processed/laws_{s}.jsonl'):add(('laws',s,'cpt'),r['text'])
    for r in records(W/'processed/extra_facts_cpt.jsonl'):add(('cail_first_stage','train','cpt_full'),r['text'])
    for r in records(W/'processed/word_index_supplement.jsonl'):add(('npc_word','index','public_statute'),r['text'])
    flush()
    with (W/'results/data_counts.csv').open('w') as f:
        w=csv.writer(f);w.writerow(['source','split','task','records','input_tokens'])
        for key,(n,t) in sorted(counts.items()):w.writerow([*key,n,t])
    (W/'manifests/counts_tokenizer.json').write_text(json.dumps(dict(tokenizer_sha256=digest(model/'tokenizer.json'),scope='去重划分后输入正文，不含生成答案及 padding',counts_sha256=digest(W/'results/data_counts.csv')),ensure_ascii=False,indent=2))
if __name__=='__main__':main()
