import collections,json,tarfile
from pathlib import Path
root=Path('/projects/qty/cpt_fulltext_v1')
with tarfile.open(root/'raw/structured-laws.tar.gz') as tar:
    counts=collections.Counter(); seen=set()
    for m in tar.getmembers():
        p=m.name.split('/')
        if len(p)!=3 or not m.isfile() or not p[-1].endswith('.json'):continue
        counts[p[1]]+=1
        if p[1] not in seen and p[-1]!='index.json':
            obj=json.load(tar.extractfile(m));print(m.name,list(obj)[:25],flush=True);seen.add(p[1])
    print(counts,flush=True)
