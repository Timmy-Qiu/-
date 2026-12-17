"""Report the matched-time result and the full billed wall time."""
import json
from pathlib import Path
root=Path(__file__).resolve().parents[2]
reports=root/"reports"
lines=["# 相同占卡时间下的 SFT 对照","","每个尺度均从相同官方 revision 的原模型开始，独立分配 120 秒。取终止前最后一个完整的四步检查点。","","|规模|实耗 s|已保存步数|训练条目（含重复）|输入 token|峰值 GiB|验证宏 EM|测试领域 EM|测试拒答 EM|测试算术 EM|测试宏 EM|","|---|---:|---:|---:|---:|---:|---:|---:|---:|---:|---:|"]
rows=[]
for directory,scale in [("test2","0.8B"),("test3","4B"),("test1","27B")]:
    run=root/directory/"time_control"
    f=run/"results/test.json"
    if not f.exists():
        lines.append(f"|{scale}|未运行||||||||||")
        continue
    snap=json.loads((run/"checkpoints/sft/complete.json").read_text())
    test=json.loads(f.read_text())
    val=json.loads((run/"results/val.json").read_text())
    fields=[scale,f'{snap["process_seconds"]:.2f}',str(snap["step"]),str(2*snap["step"]),str(snap["tokens"]),f'{snap["peak_gib"]:.2f}',f'{val["macro"]:.1%}']+[f'{test[k]:.1%}' for k in ("domain","unknown","general","macro")]
    lines.append("|"+"|".join(fields)+"|")
    rows.append(dict(scale=scale,**snap,validation_macro=val["macro"],**test))
(reports/"equal_time.json").write_text(json.dumps(rows,indent=2))
spent=sum(json.loads(s)["seconds"] for s in (reports/"formal_ledger.jsonl").read_text().splitlines())
lines+=["",f"总账本累计 {spent/3600:.4f} GPU 小时，含主矩阵、新增文档外评估及已执行的等时对照。累计时间按单卡进程实际占用墙钟时间计。训练样本数包含重复曝光，不能作为独立数据量解释。"]
(reports/"等时对照.md").write_text("\n".join(lines)+"\n")
