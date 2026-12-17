"""Verify upstream bytes, frozen splits and document isolation without rebuilding the source."""
import hashlib
import json
from pathlib import Path

root = Path(__file__).resolve().parents[2]
old = root / "test1"
def digest(path):
    with path.open("rb") as stream:
        return hashlib.file_digest(stream, "sha256").hexdigest()
audit = json.loads((old / "reports/audit.json").read_text())
for name, info in audit.items():
    if isinstance(info, dict) and "sha256" in info:
        assert digest(old / "data" / name) == info["sha256"], name
files = json.loads((old / "configs/data_manifest.json").read_text())["files"]
rows = {}
for name, info in files.items():
    path = root / "shared/splits" / (name + ".jsonl")
    assert digest(path) == info["sha256"], name
    rows[name] = [json.loads(line) for line in path.read_text().splitlines()]
    assert len(rows[name]) == info["n"]
docs = {name: {q["doc"] for q in rows[name] if q.get("doc")} for name in ("train", "val", "test")}
for a, b in (("train", "val"), ("train", "test"), ("val", "test")):
    assert docs[a].isdisjoint(docs[b])
assert {q["doc"] for q in rows["cpt"]} == docs["train"]
assert {q["id"] for q in rows["dpo"]} == {q["id"] for q in rows["train"]}
assert digest(old / "indexes/statutes.joblib") == (old / "configs/index.sha256").read_text().split()[0]
print(json.dumps(dict(verified_sources=len([v for v in audit.values() if isinstance(v,dict) and "sha256" in v]), files=files, documents={k:len(v) for k,v in docs.items()}),indent=2))
