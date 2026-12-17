"""Evaluate explicit conditions with item-level evidence and validation-only selection."""
import csv
import hashlib
import json
import common
import evaluate

def run_matrix(run, action, model, tokenizer):
    result = run/"results"
    split = "val" if action in ("val","deploy_val") else "test"
    if action=="deploy_val":
        winner=json.loads((result/"validation_winner.json").read_text())["winner"]
        methods=["base","base+rag","sft","cpt_sft","dpo",winner+"+rag"]
    elif action=="val":
        methods = ["sft","cpt_sft","dpo"]
    elif action=="baseline":
        methods = ["base","base+rag","sft"]
    else:
        winner = json.loads((result/"validation_winner.json").read_text())["winner"]
        methods = ["base","base+rag","sft","cpt_sft","dpo",winner+"+rag"]
    scores = {}
    search = common.Search()
    data = common.rows(split)
    reference = run.parent/"shared/manifests"/f"{split}_retrieval.jsonl"
    ordered = {r["id"]:r for r in map(json.loads,reference.read_text().splitlines())}
    for method in methods:
        out = result/f"{split}_{method}.jsonl"
        stage = method.split("+")[0]
        if not out.exists():
            active = evaluate.activate(model,stage).eval()
            partial = out.with_suffix(".partial")
            records = [json.loads(s) for s in partial.read_text().splitlines()] if partial.exists() else []
            assert [r["id"] for r in records]==[q["id"] for q in data[:len(records)]]
            with partial.open("a") as stream:
                for q in data[len(records):]:
                    row = evaluate.predict(active,tokenizer,search,q,"+" in method)
                    docs = [next(d for d in search.docs if d["id"]==i) for i in row["sources"]]
                    if "+" in method:
                        assert row["sources"] == ordered[q["id"]]["sources"]
                        assert [hashlib.sha256(d["text"].encode()).hexdigest() for d in docs] == ordered[q["id"]]["hashes"]
                    prompt = common.prompt(tokenizer,q["prompt"],docs)
                    row["input_tokens"] = len(tokenizer(prompt).input_ids)
                    row["prompt_sha256"] = hashlib.sha256(prompt.encode()).hexdigest()
                    row["evidence"] = [dict(id=d["id"],text=d["text"]) for d in docs]
                    row["supported"] = row["supported"] and row["citation_correct"]
                    stream.write(json.dumps(row,ensure_ascii=False)+"\n")
                    stream.flush()
            partial.replace(out)
            if stage!="base":
                model=active.unload()
        records = [json.loads(line) for line in out.read_text().splitlines()]
        assert [r["id"] for r in records]==[q["id"] for q in data]
        scores[method]=evaluate.metrics(records)
    prefix = result/("deploy_val_metrics" if action=="deploy_val" else f"{split}_metrics")
    prefix.with_suffix(".json").write_text(json.dumps(scores,indent=2))
    with prefix.with_suffix(".csv").open("w") as stream:
        writer=csv.DictWriter(stream,["method",*next(iter(scores.values()))])
        writer.writeheader()
        writer.writerows(dict(method=m,**v) for m,v in scores.items())
    if action=="val":
        (result/"validation_winner.json").write_text(json.dumps(dict(winner=max(methods,key=lambda m:scores[m]["macro"]))))
