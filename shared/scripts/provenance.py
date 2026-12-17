"""Resolve each frozen document to its raw Parquet row and verify the gold fields."""
import json
import re
from collections import defaultdict
from pathlib import Path
import pyarrow.parquet as pq

root=Path(__file__).resolve().parents[2]
data=root/"test1/data"
manifest=json.loads((data/"download_manifest.json").read_text())
source=next(m for m in manifest if "/data/" in m["path"] and m["path"].endswith(".parquet"))
lookup=defaultdict(list)
for i,row in enumerate(pq.read_table(data/source["path"]).to_pylist()):
    key=(row["title"],str(row["publish_date"])[:10],str(row["effective_date"])[:10],row["office"])
    lookup[key].append((i,row))
def read(name):
    return [json.loads(s) for s in (root/"shared/splits"/(name+".jsonl")).read_text().splitlines()]
questions={q["doc"]:(split,q) for split in ["train","val","test"] for q in read(split) if q["doc"]}
with (root/"shared/manifests/document_sources.jsonl").open("w") as out:
    for doc in read("documents"):
        key=tuple(doc[k] for k in ["title","issued","effective","office"])
        passage=doc["text"].split("\n")[-1][4:].strip()
        matches=[i for i,r in lookup[key] if passage in re.sub(r"\s+"," ",r["content"] or "")]
        assert matches,doc["id"]
        split,q=questions[doc["id"]]
        if q["kind"]=="domain":
            assert q["answer"] in key[1:]
        out.write(json.dumps(dict(id=doc["id"],split=split,raw_rows_zero_based=matches,source=source["url"],sha256=source["sha256"],license="apache-2.0",domain="中文法规资料查询"),ensure_ascii=False)+"\n")
