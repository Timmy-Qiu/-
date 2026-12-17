"""Separate appended-stage costs from full ancestry and optimizer/checkpoint storage."""
import csv
import json
from pathlib import Path
root=Path(__file__).resolve().parents[2]
rows=[]
for directory in ("test2","test3","test1"):
    folder=root/directory
    cfg=json.loads((folder/"configs/experiment.json").read_text())
    m=json.loads((folder/"configs/model.json").read_text())
    saved={}
    for s,parent in [("sft",None),("cpt",None),("cpt_sft","cpt"),("dpo","sft")]:
        stage=folder/"checkpoints"/s
        path=stage/"complete.json"
        if not path.exists(): continue
        v=json.loads(path.read_text())
        saved[s]=v
        snap=stage/v["snapshot"]
        files=list(snap.glob("*"))
        meta=saved.get(parent,{})
        assert v["parent"]==meta.get("fingerprint")
        rows.append(dict(model=m["repo"],revision=m["revision"],stage=s,parent=parent,seed=cfg["seed"],microbatch=1,
                         effective_batch=cfg["accumulation"],steps=v["step"],stage_examples=v["step"]*cfg["accumulation"],
                         stage_tokens=v["tokens"],supervised_tokens=v["answer_or_next_tokens"],reference_tokens=v["reference_tokens"],
                         chain_tokens=meta.get("tokens",0)+v["tokens"],chain_examples=(v["step"]+meta.get("step",0))*cfg["accumulation"],
                         appended_gpu_h=v["seconds"]/3600,chain_gpu_h=v["chain_seconds"]/3600,
                         stage_tokens_per_second=v["tokens"]/v["seconds"],peak_allocated_gib=v["peak_gib"],
                         base_weight_bytes=sum(f["size"] for f in m["files"] if f["rfilename"].endswith("safetensors")),
                         adapter_weight_bytes=(snap/"adapter_model.safetensors").stat().st_size,
                         final_snapshot_bytes=sum(p.stat().st_size for p in files if p.is_file()),
                         stage_checkpoint_bytes=sum(p.stat().st_size for p in stage.rglob("*") if p.is_file())))
with (root/"reports/training_costs.csv").open("w") as stream:
    w=csv.DictWriter(stream,list(rows[0]))
    w.writeheader()
    w.writerows(rows)
