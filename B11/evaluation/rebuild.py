"""Rebuild held-out STARD examples from a user-supplied upstream ZIP, offline."""
import argparse, hashlib, json, os, sys, zipfile
from pathlib import Path
here=Path(__file__).resolve().parent
sys.path.insert(0,str(here.parent/'legal_b11_budget_v3/src'))
from common import redact
def hashrow(q,gold):
    return hashlib.sha256(json.dumps([q,sorted(set(gold))],ensure_ascii=False,separators=(',',':')).encode()).hexdigest()
def rebuild(archive,dest):
    manifest=json.loads((here/'split.json').read_text())
    with zipfile.ZipFile(archive) as z:
        prefix=next(p.removesuffix('queries.json') for p in z.namelist() if p.endswith('data/queries.json'))
        blobs={k:z.read(prefix+k) for k in manifest['files']}
        assert {k:hashlib.sha256(v).hexdigest() for k,v in blobs.items()}==manifest['files'], 'Wrong STARD revision or modified files'
        names={row['id']:row['name'] for row in map(json.loads,blobs['corpus.jsonl'].splitlines())}
        by_hash={}
        for sample in json.loads(blobs['queries.json']):
            question=redact(sample['问题'])
            gold=sorted(set(names[i] for i in sample['match_id']))
            key=hashrow(question,gold)
            by_hash[key]=(question,gold)
    os.umask(0o077)
    dest.mkdir(parents=True,exist_ok=True)
    for part,hashes in manifest['splits'].items():
        assert len(set(hashes))==len(hashes) and set(hashes)<=by_hash.keys()
        a,b=[],[]
        for i,h in enumerate(hashes):
            q,g=by_hash[h]
            key=f'{part}-{i:03}'
            a.append(dict(id=key,question=q))
            b.append(dict(id=key,gold=g))
        for suffix,rows in [('inputs',a),('gold',b)]:
            path=dest/f'{part}_{suffix}.jsonl'
            path.write_text(''.join(json.dumps(x,ensure_ascii=False)+'\n' for x in rows))
        print(part,len(a),'content hashes verified')
if __name__=='__main__':
    arg=argparse.ArgumentParser()
    arg.add_argument('archive',type=Path)
    arg.add_argument('dest',type=Path)
    opt=arg.parse_args()
    rebuild(opt.archive,opt.dest)
