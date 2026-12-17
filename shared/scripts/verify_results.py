"""Cross-check reported scores, document identity, lineage and budget against artifacts."""
import json
import math
from pathlib import Path
root=Path(__file__).resolve().parents[2]
def read(path):
    return json.loads(path.read_text())
def rows(path):
    return [json.loads(s) for s in path.read_text().splitlines()]
def check(condition,msg):
    if not condition: raise ValueError(msg)
def validate_records(records,dataset,summary):
    check(len(records)==len(dataset),"missing predictions")
    for r,q in zip(records,dataset,strict=True):
        check(all(r[k]==v for k,v in q.items()),"mismatched frozen item")
    for k in ("domain","general","unknown"):
        group=[r for r in records if r["kind"]==k]
        check(math.isclose(sum(q["correct"] for q in group)/len(group),summary[k]),k)
    check(math.isclose(summary["macro"],sum(summary[k] for k in ["domain","general","unknown"])/3),"macro")
counts={}
for directory in ("test1","test2","test3"):
    run=root/directory
    winner=read(run/"results/validation_winner.json")["winner"]
    val=read(run/"results/val_metrics.json")
    check(winner==max(["sft","cpt_sft","dpo"],key=lambda k:val[k]["macro"]),"winner")
    n=0
    for split in ("test","val"):
        data=rows(root/"shared/splits"/(split+".jsonl"))
        expected={r["id"]:r["sources"] for r in rows(root/"shared/manifests"/(split+"_retrieval.jsonl"))}
        metrics=read(run/"results"/(split+"_metrics.json"))
        methods=["sft","cpt_sft","dpo"] if split=="val" else ["base","base+rag","sft","cpt_sft","dpo",winner+"+rag"]
        check(set(metrics)==set(methods),directory)
        for method in methods:
            output=rows(run/"results"/f"{split}_{method}.jsonl")
            validate_records(output,data,metrics[method])
            if method.endswith("+rag"):
                check(all(r["sources"]==expected[r["id"]] for r in output),"retrieval order")
            n+=len(output)
    data=rows(root/"shared/splits/test.jsonl")
    heldout=rows(run/"results/heldout_base.jsonl")
    validate_records(heldout,data,read(run/"results/heldout_base.json"))
    train_docs={q["doc"] for q in rows(root/"shared/splits/train.jsonl")}
    check(all(set(r["sources"])<=train_docs for r in heldout),"held-out index leaked")
    counts[directory]=dict(primary_predictions=n,heldout=len(heldout))
    for stage,parent in [("cpt_sft","cpt"),("dpo","sft")]:
        a=read(run/"checkpoints"/stage/"complete.json")
        b=read(run/"checkpoints"/parent/"complete.json")
        check(a["parent"]==b["fingerprint"],"adapter ancestry")
    deployment=run/"results/deploy_val_metrics.json"
    if deployment.exists():
        val_scores=read(deployment)
        check(len(val_scores)==6,"incomplete deployment validation")
        gold=rows(root/"shared/splits/val.jsonl")
        for method,summary in val_scores.items():
            records=rows(run/"results"/f"val_{method}.jsonl")
            validate_records(records,gold,summary)
            if method.endswith("+rag"):
                expected={r["id"]:r["sources"] for r in rows(root/"shared/manifests/val_retrieval.jsonl")}
                check(all(r["sources"]==expected[r["id"]] for r in records),"validation retrieval mismatch")
        counts[directory]["additional_validation_predictions"]=72
    timed=run/"time_control/results"
    if timed.exists() and (timed/"test.json").exists():
        for split in ("val","test"):
            validate_records(rows(timed/(split+".jsonl")),rows(root/"shared/splits"/(split+".jsonl")),read(timed/(split+".json")))
        counts[directory]["timed_predictions"]=72
elapsed=sum(r["seconds"] for r in rows(root/"reports/formal_ledger.jsonl"))
check(elapsed<=3600,"budget overrun")
print(json.dumps(dict(counts=counts,billed_gpu_hours=elapsed/3600),indent=2))
