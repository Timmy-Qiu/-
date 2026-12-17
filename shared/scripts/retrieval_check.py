"""Freeze ordered references for model-independent evidence comparison."""
import hashlib
import json
import sys
from pathlib import Path
root=Path(__file__).resolve().parents[2]
sys.path.insert(0,str(root/"test1/scripts"))
import common

search=common.Search()
for split in ["val","test"]:
    records=[]
    for q in common.rows(split):
        docs,_=search.query(q["prompt"])
        records.append(dict(id=q["id"],sources=[d["id"] for d in docs],
                            hashes=[hashlib.sha256(d["text"].encode()).hexdigest() for d in docs]))
    path=root/"shared/manifests"/f"{split}_retrieval.jsonl"
    content="".join(json.dumps(r)+"\n" for r in records)
    if path.exists() and path.read_text()!=content:
        raise RuntimeError("Retrieval order changed")
    path.write_text(content)
    if split=="val":
        gold={q["id"]:q["doc"] for q in common.rows(split) if q["kind"]=="domain"}
        print("validation recall",sum(gold[r["id"]] in r["sources"] for r in records if r["id"] in gold),len(gold))
