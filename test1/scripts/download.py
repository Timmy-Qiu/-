"""Download the pinned official snapshot and verify every weight shard."""
import concurrent.futures
import hashlib
import json
import os
import time
import pathlib
import subprocess
import urllib.parse

root = pathlib.Path(__file__).resolve().parents[1]
repo = "Qwen/Qwen3.5-27B"
url = "https://huggingface.co/" + repo
dest = root / "models/Qwen3.5-27B"
dest.mkdir(exist_ok=True)
manifest = root / "configs/model.json"
def fetch(url):
    return json.loads(subprocess.check_output(["curl","-fsSL","--retry","3",url]))
if not manifest.exists():
    info = fetch("https://huggingface.co/api/models/" + repo + "?blobs=true")
    manifest.write_text(json.dumps(dict(repo=repo,revision=info["sha"],license=info["cardData"]["license"],files=info["siblings"]),indent=2))
meta = json.loads(manifest.read_text())
def download(item):
    name = item["rfilename"]
    if "/" in name or name.startswith("."):
        return
    path = dest / name
    def valid(p):
        if not p.exists() or p.stat().st_size != item["size"]:
            return False
        with p.open("rb") as stream:
            if "lfs" in item:
                return hashlib.file_digest(stream,"sha256").hexdigest() == item["lfs"]["sha256"]
            h = hashlib.sha1(f"blob {item['size']}\0".encode())
            h.update(stream.read())
            return h.hexdigest() == item["blobId"]
    if valid(path):
        return
    tmp = path.with_suffix(path.suffix+".part")
    link=url+"/resolve/"+meta["revision"]+"/"+urllib.parse.quote(name)
    chunk=16*1024*1024
    if item["size"]<=chunk:
        subprocess.run(["curl","-fsSL","--retry","4","--max-time","120","-o",str(tmp),link],check=True)
    else:
        mirror_metadata=root/"cache/ms-files.json"
        mirrors={x["Name"]:x for x in json.loads(mirror_metadata.read_text())["Data"]["Files"]} if mirror_metadata.exists() else {}
        mirror=mirrors.get(name,{})
        mirror_url=("https://modelscope.cn/models/"+repo+"/resolve/"+mirror["Revision"]+"/"+name) if mirror.get("Sha256")==item["lfs"]["sha256"] else link
        parts=dest/(".parts-"+name)
        parts.mkdir(exist_ok=True)
        def piece(start):
            end=min(start+chunk,item["size"])-1
            target=parts/str(start)
            if target.exists() and target.stat().st_size==end-start+1:
                return target
            partial=pathlib.Path(str(target)+".tmp")
            for attempt in range(14):
                offset=partial.stat().st_size if partial.exists() else 0
                if offset==end-start+1:
                    partial.replace(target)
                    return target
                if offset>end-start+1:
                    partial.unlink()
                    offset=0
                begin=start+offset
                fragment=pathlib.Path(str(target)+".fragment")
                headers=pathlib.Path(str(target)+".headers")
                endpoint=mirror_url if attempt%4!=3 else link
                transfer=subprocess.run(["curl","-fsSL","--connect-timeout","15","--max-time","100","--range",f"{begin}-{end}","-D",str(headers),"-o",str(fragment),endpoint+f"?range={begin}-{end}&attempt={attempt}"])
                import re
                domains=re.findall(r"(?im)^content-range:\s*bytes (\d+)-(\d+)/(\d+)",headers.read_text(errors="replace")) if headers.exists() else []
                if domains and tuple(map(int,domains[-1]))==(begin,end,item["size"]) and fragment.exists() and fragment.stat().st_size<=end-begin+1:
                    with partial.open("ab") as out, fragment.open("rb") as inp:
                        shutil.copyfileobj(inp,out)
                fragment.unlink(missing_ok=True)
                if partial.exists() and partial.stat().st_size==end-start+1:
                    partial.replace(target)
                    return target
            raise IOError(f"range download failed {name} {start}")
        import shutil
        with concurrent.futures.ThreadPoolExecutor(6) as workers, tmp.open("wb") as out:
            for part in workers.map(piece,range(0,item["size"],chunk)):
                with part.open("rb") as source:
                    shutil.copyfileobj(source,out)
    if not valid(tmp):
        raise ValueError("checksum: "+name)
    tmp.replace(path)
    if item["size"]>chunk:
        shutil.rmtree(parts)
    print(name,flush=True)
if __name__=="__main__":
    with concurrent.futures.ThreadPoolExecutor(4) as pool:
        list(pool.map(download,meta["files"]))
