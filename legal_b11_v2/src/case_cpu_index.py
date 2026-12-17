"""Append training-only case vectors for a CPU development sensitivity comparison."""
import json
import sqlite3
from pathlib import Path

import faiss
import numpy as np
import torch

from dense_cpu_dev import QueryEncoder
from pack import W,digest


def main():
    torch.set_num_threads(2)
    root=W/'indexes/dense/cpu_case_supplement'
    root.mkdir(exist_ok=True,parents=True)
    base=json.loads((W/'manifests/dense_laws.json').read_text())
    corpus=json.loads((W/'manifests/bm25_all_cases.json').read_text())
    assert corpus['parent_sha256']==base['sqlite_hash'] and digest(Path(base['path']))==base['sha256']
    db=sqlite3.connect(f'file:{W}/indexes/laws_all_cases_bm25.sqlite?mode=ro',uri=True)
    assert db.execute('SELECT COUNT(*) FROM docs').fetchone()[0]==corpus['documents']
    index=faiss.read_index(base['path'])
    encoder=QueryEncoder()
    stamp=digest(W/'src/case_cpu_index.py')[:16]+'-'+corpus['index_sha256'][:12]+'-'+base['revision'][:12]
    folder=root/stamp;folder.mkdir(exist_ok=True)
    for start in range(index.ntotal,corpus['documents'],32):
        batch=list(db.execute('SELECT name,body FROM docs WHERE id>? AND id<=? ORDER BY id',(start,start+32)))
        assert batch and all(name.startswith('[案例]') for name,_ in batch)
        out=folder/f'{start}.npy'
        if not out.exists():
            texts=[n+'\n'+b for n,b in batch]
            vec=np.concatenate([encoder.encode(texts[i:i+2]) for i in range(0,len(texts),2)])
            temporary=out.with_suffix('.part')
            with temporary.open('wb') as f:np.save(f,vec)
            temporary.replace(out)
        vec=np.load(out)
        assert vec.shape==(len(batch),index.d) and np.allclose(np.linalg.norm(vec,axis=1),1,atol=1.e-4)
        index.add(vec)
        print(json.dumps(dict(added=index.ntotal-base['total'],target=corpus['documents']-base['total'])),flush=True)
    index_path=folder/'flat.faiss'
    faiss.write_index(index,str(index_path))
    report=dict(path=str(index_path),sha256=digest(index_path),total=index.ntotal,revision=base['revision'],
        sqlite_hash=corpus['index_sha256'],case_device='CPU float32',laws_index=base['sha256'])
    (W/'manifests/dense_laws_cases_cpu_supplement.json').write_text(json.dumps(report,indent=2))


if __name__=='__main__':main()
