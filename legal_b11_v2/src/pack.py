import argparse,hashlib,json
import numpy as np
from transformers import AutoTokenizer
from laws import W,sha
from cail import redact
def digest(path):
    with path.open('rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def main():
    p=argparse.ArgumentParser();p.add_argument('--scale',default='test2');args=p.parse_args()
    base=next((W.parent/args.scale/'models').glob('Qwen*'))
    tok=AutoTokenizer.from_pretrained(base,local_files_only=True)
    out=W/'processed'/args.scale;out.mkdir(exist_ok=True)
    groups={};docs={};info={}
    for split in ['test','dev','train']:
        file=W/f'processed/laws_{split}.jsonl'
        with file.open() as f: rows=[json.loads(l) for l in f]
        groups[split]={r['group_id'] for r in rows}
        docs[split]={r['id'] for r in rows}
        if split=='test': continue
        rows.sort(key=lambda r:sha('7/doc/'+r['id']))
        data=[]; ids=[];budget=5000000 if split=='train' else 32768
        for r in rows:
            tokens=tok.encode(redact(r['text']),add_special_tokens=False)+[tok.eos_token_id]
            data.extend(tokens);ids.append(r['id'])
            if len(data)>=budget:break
        # A deterministic token-budget milestone. Keep a document's final EOS if clipped.
        seq=np.array(data[:budget],dtype=np.int32);seq[-1]=tok.eos_token_id
        fileout=out/f'cpt_{split}.npy'
        np.save(fileout,seq)
        info[split]=dict(source_sha256=digest(file),tokens=len(seq),documents=ids,sha256=digest(fileout))
    for a,b in [('train','dev'),('test','train'),('test','dev')]:
        assert groups[a].isdisjoint(groups[b]) and docs[a].isdisjoint(docs[b])
    info.update(tokenizer_sha256=digest(base/'tokenizer.json'),historical_exposure='未知',scope='法规单源首个5M里程碑',group_intersections=0)
    (out/'cpt_freeze.json').write_text(json.dumps(info,ensure_ascii=False,indent=2))
if __name__=='__main__':main()
