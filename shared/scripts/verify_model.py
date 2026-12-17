"""Validate weights against the pinned upstream file hashes."""
import hashlib
import json
import sys
from pathlib import Path

root = Path(sys.argv[1])
meta = json.loads((root/"configs/model.json").read_text())
directory = root/"models"/meta["repo"].split("/")[-1]
result = {}
for item in meta["files"]:
    name = item["rfilename"]
    if "/" in name or name.startswith("."):
        continue
    path = directory/name
    assert path.stat().st_size == item["size"],name
    with path.open("rb") as stream:
        if "lfs" in item:
            digest = hashlib.file_digest(stream,"sha256").hexdigest()
            expected = item["lfs"]["sha256"]
        else:
            digest = hashlib.sha1(f"blob {item['size']}\0".encode()+stream.read()).hexdigest()
            expected = item["blobId"]
    assert digest==expected,name
    result[name]=digest
print(json.dumps(dict(repo=meta["repo"],revision=meta["revision"],files=result),indent=2))
