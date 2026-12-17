"""Retain cold-request latency alongside robust serial latency summaries."""
import csv
import json
import statistics
from pathlib import Path
root=Path(__file__).resolve().parents[2]
records=[]
for directory in ["test2","test3","test1"]:
    run=root/directory
    for path in sorted((run/"results").glob("test_*.jsonl")):
        rows=[json.loads(s) for s in path.read_text().splitlines()]
        if len(rows)!=48 or any("generate_seconds" not in r for r in rows): continue
        times=[r["retrieval_seconds"]+r["generate_seconds"] for r in rows]
        records.append(dict(directory=directory,method=path.stem.removeprefix("test_"),requests=len(times),
                            first_seconds=times[0],mean_seconds=statistics.mean(times),median_seconds=statistics.median(times),
                            p95_seconds=statistics.quantiles(times,n=20,method="inclusive")[-1],
                            warm_median_seconds=statistics.median(times[1:]),output_tokens=sum(r["new_tokens"] for r in rows),
                            generation_tok_per_s=sum(r["new_tokens"] for r in rows)/sum(r["generate_seconds"] for r in rows)))
with (root/"reports/latency.csv").open("w") as stream:
    w=csv.DictWriter(stream,list(records[0]))
    w.writeheader()
    w.writerows(records)
