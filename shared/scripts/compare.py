"""Summarize paired outcomes and attribute observable RAG failures."""
import csv
import json
from collections import Counter
from pathlib import Path
root=Path(__file__).resolve().parents[2]
out=root/"reports"
audit=[]
examples=[]
for directory in ("test2","test3","test1"):
    run=root/directory
    def read(method):
        f=run/"results"/f"test_{method}.jsonl"
        return {r["id"]:r for r in map(json.loads,f.read_text().splitlines())} if f.exists() else {}
    winner=run/"results/validation_winner.json"
    pairs=[("base","base+rag"),("base","sft"),("sft","cpt_sft"),("sft","dpo")]
    if winner.exists():
        method=json.loads(winner.read_text())["winner"]
        pairs.append((method,method+"+rag"))
    for left,right in pairs:
        a,b=read(left),read(right)
        if not a or not b: continue
        assert a.keys()==b.keys()
        for kind in ("domain","unknown","general"):
            ids=[k for k,r in a.items() if r["kind"]==kind]
            changes=[int(b[k]["correct"])-int(a[k]["correct"]) for k in ids]
            audit.append(dict(directory=directory,left=left,right=right,kind=kind,n=len(ids),improved=changes.count(1),regressed=changes.count(-1),delta_em=sum(changes)/len(ids)))
        if right.endswith("+rag"):
            seen=set()
            for k,r in b.items():
                if r["kind"]!="domain": continue
                reason=("检索未命中" if not r["retrieved"] else "已检索但答案错误" if not r["correct"] else "引用或支持不足" if not(r["citation_correct"] and r["supported"]) else "答案与引证均正确")
                if reason not in seen:
                    examples.append(dict(directory=directory,method=right,category=reason,id=k,question=r["prompt"],gold=r["answer"],closed_book=a[k]["output"],rag=r["output"],sources=r["sources"]))
                    seen.add(reason)
with (out/"paired_changes.csv").open("w") as stream:
    w=csv.DictWriter(stream,list(audit[0]))
    w.writeheader()
    w.writerows(audit)
(out/"examples.json").write_text(json.dumps(examples,ensure_ascii=False,indent=2))
