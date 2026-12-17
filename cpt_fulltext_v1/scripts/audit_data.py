"""Independent checks on representative tokenizer counts and source slicing."""
import hashlib,json,random
from collections import Counter,defaultdict
from pathlib import Path
from transformers import AutoTokenizer
ROOT=Path('/projects/qty/cpt_fulltext_v1')
tok=AutoTokenizer.from_pretrained(ROOT.parent/'test1/models/Qwen3.5-27B',local_files_only=True)
docs={q['id']:q for line in (ROOT/'data/documents.jsonl').open() if (q:=json.loads(line))}
samples=defaultdict(list); totals=Counter(); rng=random.Random(20261210)
for split in ('train','validation'):
    for line in (ROOT/f'data/{split}.jsonl').open():
        q=json.loads(line);d=docs[q['document_id']]
        assert q['text']==d['title']+'\n'+d['body'][q['char_start']:q['char_end']]
        key=(split,q['source']);totals[str(key)]+=1
        bag=samples[key];n=totals[str(key)]
        if len(bag)<40:bag.append(q)
        else:
            j=rng.randrange(n)
            if j<40:bag[j]=q
checked=0
for key,bag in samples.items():
    for q in bag:
        assert len(tok.encode(q['text'],add_special_tokens=False))+1==q['token_count'],q['id']
        assert q['token_count']<=1024
        checked+=1
report=dict(all_chunk_source_slices_verified=True,tokenizer_recount_sample=checked,sampled_per_split_source={str(k):len(v) for k,v in samples.items()},seed=20261210)
(ROOT/'audit/independent_data_check.json').write_text(json.dumps(report,ensure_ascii=False,indent=2)+'\n')
print(json.dumps(report,ensure_ascii=False,indent=2))
