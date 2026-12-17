"""Freeze expanded CPT documents and pack every token with document EOS boundaries."""
import argparse,collections,json
from pathlib import Path
import numpy as np
from transformers import AutoTokenizer
from laws import W,sha
from pack import digest
from cail import redact
from unify import records
def main():
    a=argparse.ArgumentParser();a.add_argument('--scale',default='test2');args=a.parse_args()
    base=next((W.parent/args.scale/'models').glob('Qwen*'))
    tok=AutoTokenizer.from_pretrained(base,local_files_only=True)
    source=[W/'processed/laws_train.jsonl',W/'processed/extra_facts_cpt.jsonl']
    assert digest(source[1])==json.loads((W/'manifests/extra_facts.json').read_text())['sha256']
    # Supervised and held-out rows remained outside the first-stage candidate pool.
    rows=[]
    for p in source:rows.extend(records(p))
    rows.sort(key=lambda r:sha('7/full/'+r['id']))
    folder=W/'processed'/args.scale/'full_cpt';folder.mkdir(exist_ok=True,parents=True)
    stream=folder/'tokens.u32';tmp=stream.with_suffix('.part');counts=collections.Counter();docs=collections.Counter()
    with tmp.open('wb') as f:
        for i in range(0,len(rows),32):
            batch=rows[i:i+32];texts=[redact(r['text']) for r in batch]
            enc=tok(texts,add_special_tokens=False,verbose=False)['input_ids']
            for r,ids in zip(batch,enc):
                ids.append(tok.eos_token_id);np.asarray(ids,dtype='<u4').tofile(f);counts[r['source']]+=len(ids);docs[r['source']]+=1
    tmp.replace(stream);assert stream.stat().st_size==sum(counts.values())*4
    (folder/'freeze.json').write_text(json.dumps(dict(tokens=counts,documents=docs,bytes=stream.stat().st_size,sha256=digest(stream),source_hashes={str(p):digest(p) for p in source},tokenizer=digest(base/'tokenizer.json'),order_seed=7),ensure_ascii=False,indent=2))
if __name__=='__main__':main()
