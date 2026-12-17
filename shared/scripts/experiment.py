"""Run one scale against the frozen legal metadata benchmark."""
import argparse
import json
import os
import sys
from pathlib import Path

root = Path(__file__).resolve().parents[2]
p = argparse.ArgumentParser()
p.add_argument("scale", choices=["test1", "test2", "test3"])
p.add_argument("action", choices=["smoke", "train", "val", "test", "infer", "probe", "baseline", "deploy_val", "timed_eval", "heldout"])
p.add_argument("--stage", choices=["base","cpt","sft","cpt_sft","dpo"], default="sft")
p.add_argument("--rag", action="store_true")
p.add_argument("--question", default="计算 3 + 4，只回答整数。")
args = p.parse_args()
parent = root / args.scale
run = Path(os.environ.get("QTY_RUN_OVERRIDE",parent))
for var, name in [("HF_HOME","hf"),("TORCH_HOME","torch"),("XDG_CACHE_HOME","xdg"),("TRITON_CACHE_DIR","triton"),("TORCHINDUCTOR_CACHE_DIR","inductor"),("CUDA_CACHE_PATH","cuda")]:
    os.environ[var] = str(root / "shared/cache" / name)
os.environ["HF_HUB_OFFLINE"] = "1"
os.environ.setdefault("CUDA_VISIBLE_DEVICES","0")
sys.path.insert(0,str(root / "test1/scripts"))
import common
common.ROOT = run
cfg = json.loads((run / "configs/experiment.json").read_text())
common.CFG = cfg
meta = json.loads((parent / "configs/model.json").read_text())
common.MODEL = run / "models" / meta["repo"].split("/")[1]
# Match the historical 27B stop conditions even when the upstream snapshot
# omits generation_config.json.
upstream_load = common.load
def load_with_stop_tokens():
    model, tok = upstream_load()
    model.generation_config.eos_token_id = [tok.convert_tokens_to_ids("<|im_end|>"),tok.convert_tokens_to_ids("<|endoftext|>")]
    model.generation_config.pad_token_id = tok.convert_tokens_to_ids("<|endoftext|>")
    return model,tok
common.load = load_with_stop_tokens
import evaluate
if args.action in ("train","smoke"):
    import train
    import fcntl
    if os.environ.get("QTY_TIME_CONTROL") == "1":
        original_rows = train.rows
        def repeated_rows(name):
            data = original_rows(name)
            return data * (1+(cfg["steps"]*cfg["accumulation"])//len(data)) if name=="train" else data
        train.rows = repeated_rows
    if args.stage == "base":
        p.error("base has no training stage")
    directory = run / "checkpoints" / (("smoke_" if args.action=="smoke" else "") + args.stage)
    directory.mkdir(exist_ok=True)
    with (directory / ".writer.lock").open("a") as lock:
        fcntl.flock(lock, fcntl.LOCK_EX)
        train.run(args.stage,args.action=="smoke")
elif args.action in ("test","val","baseline","deploy_val"):
    from matrix_eval import run_matrix
    run_matrix(run,args.action,*common.load())
elif args.action == "timed_eval":
    model,tok = common.load()
    model = evaluate.activate(model,"sft").eval()
    for split in ("val","test"):
        records = [evaluate.predict(model,tok,None,q,False) for q in common.rows(split)]
        out = run/"results"/split
        out.with_suffix(".jsonl").write_text("".join(json.dumps(r,ensure_ascii=False)+"\n" for r in records))
        out.with_suffix(".json").write_text(json.dumps(evaluate.metrics(records),indent=2))
elif args.action == "heldout":
    # Exclude held-out documents before fitting sparse vocabulary and SVD.
    from sklearn.preprocessing import normalize
    train_ids = {q["doc"] for q in common.rows("train")}
    docs = [d for d in common.rows("documents") if d["id"] in train_ids]
    enc = common.TfidfVectorizer(analyzer="char",ngram_range=(1,3),sublinear_tf=True)
    mat = enc.fit_transform([d["title"]+" "+d["text"] for d in docs])
    proj = common.TruncatedSVD(n_components=96,random_state=cfg["seed"])
    search = common.Search()
    search.docs,search.encoder,search.matrix,search.projection,search.embeddings = docs,enc,mat,proj,normalize(proj.fit_transform(mat))
    model,tok = common.load()
    model = evaluate.activate(model,args.stage).eval()
    records = [evaluate.predict(model,tok,search,q,True) for q in common.rows("test")]
    prefix = run / "results" / ("heldout_"+args.stage)
    prefix.with_suffix(".jsonl").write_text("".join(json.dumps(r,ensure_ascii=False)+"\n" for r in records))
    metrics = evaluate.metrics(records)
    domain = [r for r in records if r["kind"]=="domain"]
    assert not any(r["retrieved"] for r in domain)
    metrics["heldout_domain_refusal"] = sum(r["refusal"] for r in domain)/len(domain)
    metrics["heldout_domain_closed_book_em"] = metrics["domain"]
    prefix.with_suffix(".json").write_text(json.dumps(metrics,indent=2))
else:
    model,tok = common.load()
    if args.action == "probe":
        from peft import PeftModel
        directory = run / "checkpoints" / ("smoke_"+args.stage)
        snap = json.loads((directory / "complete.json").read_text())
        import torch
        from peft import prepare_model_for_kbit_training
        model = prepare_model_for_kbit_training(model,use_gradient_checkpointing=False)
        model = PeftModel.from_pretrained(model,directory / snap["snapshot"],is_trainable=True)
        optimizer = torch.optim.AdamW((x for x in model.parameters() if x.requires_grad),lr=cfg["lr"])
        optimizer.load_state_dict(torch.load(directory / snap["snapshot"] / "optimizer.pt",map_location="cuda",weights_only=True))
        assert optimizer.state and all(torch.isfinite(st["exp_avg"]).all() for st in optimizer.state.values())
        assert all(int(st["step"]) == snap["step"] for st in optimizer.state.values())
        with torch.autocast("cuda",dtype=torch.bfloat16):
            plain, _, _ = evaluate.answer(model.eval(),tok,"计算 3 + 4，只回答整数。",[],max_new_tokens=6)
        log = (run / "logs" / f"smoke_{args.stage}.log").read_text()
        assert plain and ("smoke inference "+plain) in log, (plain,log[-120:])
        from train import fingerprint
        assert fingerprint(model) == snap["fingerprint"]
    else:
        model = evaluate.activate(model,args.stage)
    docs = common.Search().query(args.question)[0] if args.rag else []
    print(json.dumps(dict(answer=evaluate.answer(model.eval(),tok,args.question,docs)[0],sources=[d["id"] for d in docs]),ensure_ascii=False))
