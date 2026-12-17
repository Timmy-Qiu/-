import json
from pathlib import Path
root=Path(__file__).resolve().parents[2]
out=root/"reports"
matrix=json.loads((out/"matrix.json").read_text())
values=[]
for directory in ["test2","test3","test1"]:
    run=root/directory
    scores=json.loads((run/"results/deploy_val_metrics.json").read_text())
    model=json.loads((run/"configs/model.json").read_text())
    size=sum(x["size"] for x in model["files"] if x["rfilename"].endswith("safetensors"))
    for method,v in scores.items():
        record=next(m for m in matrix if m["model"]==model["repo"].split("/")[-1] and m["method"]==method)
        values.append(dict(model=model["repo"],method=method,macro=v["macro"],supported=v["evidence_supported"] or 0,bytes=size,chain_gpu_h=record["chain_gpu_h"]))
def choose(keys):
    return min(values,key=lambda r:tuple(-r[k] if k in ["macro","supported"] else r[k] for k in keys))
selected=dict(evidence_first=choose(["macro","supported","bytes","chain_gpu_h"]),resource_first=choose(["macro","bytes","chain_gpu_h","supported"]),validation=values)
(out/"deployment_validation.json").write_text(json.dumps(selected,indent=2))
