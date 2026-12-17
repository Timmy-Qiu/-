"""Write an evidence-based current report, including incomplete conditions."""
import json
from pathlib import Path

root=Path(__file__).resolve().parents[2]
out=root/"reports"
lines=["# 运行状态与预检实测","","## 单步检查","","阶段时间包含加载、首次编译和简短生成。显存为 PyTorch 峰值分配量。","","|规模|阶段|状态|损失|梯度范数|输入 token|秒|峰值 GiB|","|---|---|---|---:|---:|---:|---:|---:|"]
for folder in ("test2","test3","test1"):
    run=root/folder
    name=json.loads((run/"configs/model.json").read_text())["repo"].split("-")[-1]
    for stage in ("sft","cpt","cpt_sft","dpo"):
        complete=run/"checkpoints"/("smoke_"+stage)/"complete.json"
        if complete.exists():
            v=json.loads(complete.read_text())
            cells=[name,stage,"已完成（历史）" if folder=="test1" else "已完成",f'{v["loss"]:.4f}',f'{v["grad_norm"]:.4f}',str(v["tokens"]),f'{v["seconds"]:.2f}',f'{v["peak_gib"]:.2f}']
        else:
            cells=[name,stage,"尚无完成记录","","","","",""]
        lines.append("|"+"|".join(cells)+"|")
lines+=["","## 正式结果","","|规模|组别|方法|状态|领域 EM|通用 EM|拒答 EM|无依据作答代理|引用正确|平均延迟 s|整链 GPU h|","|---|---|---|---|---:|---:|---:|---:|---:|---:|---:|"]
def fmt(x):
    return "" if x is None else f"{x:.4f}"
for r in json.loads((out/"matrix.json").read_text()):
    lines.append("|"+"|".join([r["model"],r["group"],r["method"],r["status"]]+[fmt(r.get(k)) for k in ["domain","general","unknown","unknown_nonrefusal","citation_accuracy","mean_latency","chain_gpu_h"]])+"|")
(out/"运行状态.md").write_text("\n".join(lines)+"\n")
