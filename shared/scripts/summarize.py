"""Collect completed test conditions and training-chain costs. Leave absent results blank."""
import csv
import json
from pathlib import Path
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt

root = Path(__file__).resolve().parents[2]
out = root / "reports"
records = []
for directory in ["test2","test3","test1"]:
    run = root / directory
    name = json.loads((run/"configs/model.json").read_text())["repo"].split("/")[-1]
    results = run/"results"
    winner = results/"validation_winner.json"
    selected = json.loads(winner.read_text())["winner"] if winner.exists() else None
    path = results/"test_metrics.json"
    scores = json.loads(path.read_text()) if path.exists() else {}
    for label,method in zip("ABCDEF",["base","base+rag","sft","cpt_sft","dpo",(selected or "winner")+"+rag"]):
        stage = method.split("+")[0]
        cost = run/"checkpoints"/stage/"complete.json"
        training = json.loads(cost.read_text()) if cost.exists() else {}
        records.append(dict(model=name,group=label,method=method,status="已完成" if method in scores else "未运行",
                            stage_gpu_h=training["seconds"]/3600 if training else (0 if stage=="base" else None),
                            chain_gpu_h=training["chain_seconds"]/3600 if training else (0 if stage=="base" else None),
                            peak_gib=training.get("peak_gib"),**scores.get(method,{})))
keys = list(dict.fromkeys(k for r in records for k in r))
with (out/"matrix.csv").open("w") as stream:
    w=csv.DictWriter(stream,keys)
    w.writeheader()
    w.writerows(records)
(out/"matrix.json").write_text(json.dumps(records,ensure_ascii=False,indent=2))
fig, axes = plt.subplots(1,2,figsize=(10,4))
for name in dict.fromkeys(r["model"] for r in records):
    done = [r for r in records if r["model"]==name and "macro" in r]
    if not done:
        continue
    axes[0].scatter([r["chain_gpu_h"] for r in done],[r["macro"] for r in done],label=name)
    d={r["group"]:r for r in done}
    pairs=[(a,b) for a,b in [("A","B"),("A","C"),("C","D"),("C","E")] if a in d and b in d]
    if "F" in d:
        parent=next(r["group"] for r in done if r["method"]==d["F"]["method"].split("+")[0])
        pairs.append((parent,"F"))
    axes[1].plot([a+"→"+b for a,b in pairs],[d[b]["macro"]-d[a]["macro"] for a,b in pairs],"o",label=name)
axes[0].set(xlabel="Training chain (GPU hours)",ylabel="Test macro EM",ylim=(-.03,1.04))
axes[1].set(xlabel="Condition comparison",ylabel="Change in test macro EM",ylim=(-1,1))
for ax in axes:
    ax.grid(alpha=.2)
    ax.legend()
fig.tight_layout()
fig.savefig(out/"cost_and_gain.png",dpi=180)
