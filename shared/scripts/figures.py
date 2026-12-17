"""Render full-matrix comparison and equal-GPU-time performance figures."""
import json
from pathlib import Path
import numpy as np
import matplotlib
matplotlib.use("Agg")
import matplotlib.pyplot as plt
root=Path(__file__).resolve().parents[2]
out=root/"reports"
records=json.loads((out/"matrix.json").read_text())
labels=["0.8B","4B","27B"]
colors=["#32748b","#b66127","#5e568f"]
fig,axs=plt.subplots(2,2,figsize=(10,7),constrained_layout=True)
for i,(label,color) in enumerate(zip(labels,colors)):
    data={r["group"]:r for r in records if r["model"].endswith("-"+label)}
    x=np.arange(6)+(i-1)*.25
    for ax,key,title in zip(axs.flat,["domain","macro","mean_latency","chain_gpu_h"],["Domain exact match","Macro exact match","Latency incl. retrieval (seconds)","Training chain (GPU hours)"]):
        ax.bar(x,[data[g].get(key) or 0 for g in "ABCDEF"],width=.23,color=color,label=label)
        ax.set_xticks(range(6),list("ABCDEF"))
        ax.set_title(title)
        ax.grid(axis="y",alpha=.2)
        ax.set_axisbelow(True)
axs[0,0].legend(ncol=3,loc="lower center")
fig.savefig(out/"scale_comparison.png",dpi=180)
plt.close(fig)
timed=json.loads((out/"equal_time.json").read_text())
if len(timed)==3:
    fig,axs=plt.subplots(1,2,figsize=(9,3.8),constrained_layout=True)
    x=np.arange(3)
    for i,(key,label) in enumerate([("domain","Domain"),("unknown","Unanswerable"),("general","Arithmetic")]):
        axs[0].bar(x+(i-1)*.25,[r[key] for r in timed],width=.24,color=colors[i],label=label)
    axs[0].set_xticks(x,labels)
    axs[0].set_ylabel("Exact match")
    axs[0].legend(fontsize=8)
    axs[1].bar(labels,[r["tokens"] for r in timed],color=colors)
    axs[1].set_ylabel("Tokens in last committed snapshot")
    fig.suptitle("SFT under a 120-second process-wall allocation")
    fig.savefig(out/"equal_time.png",dpi=180)
