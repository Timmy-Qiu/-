import collections,json
from pack import W,digest
def main():
    root=W.parent;src=root/'cpt_fulltext_v1/audit/original_files.json';snap=json.loads(src.read_text());good=0;missing=[];diff=[]
    for rel,meta in snap.items():
        p=root/rel
        if not p.is_file():missing.append(rel);continue
        if p.stat().st_size!=meta['bytes'] or digest(p)!=meta['sha256']:diff.append(rel);continue
        good+=1
    (W/'manifests/historical_results_integrity.json').write_text(json.dumps(dict(preexisting_snapshot_sha256=digest(src),entries=len(snap),identical=good,missing=missing,changed=diff),ensure_ascii=False,indent=2))
if __name__=='__main__':main()
