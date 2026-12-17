from pathlib import Path
import hashlib,json,os,subprocess
import pyarrow.parquet as pq
W=Path(os.environ['W'])
root=W.parent
rows=[]
for p in ['test2','test3','test1']:
    raw=subprocess.check_output([os.environ['PY'],root/'shared/scripts/verify_model.py',root/p])
    (W/f'manifests/{p}.weights.json').write_bytes(raw)
for item in json.loads((root/'server_kit/download_manifest.json').read_text()):
    if not item['path'].startswith(('disc_law_sft/','chinese_law_and_regulations/')): continue
    p=root/'test1/data'/item['path']
    with p.open('rb') as f: sha=hashlib.file_digest(f,'sha256').hexdigest()
    assert sha==item['sha256'] and p.stat().st_size==item['bytes']
    n=None
    if p.suffix=='.parquet': n=pq.ParquetFile(p).metadata.num_rows
    if p.suffix=='.jsonl':
        with p.open() as f: n=sum(bool(json.loads(line)['input']) for line in f)
    rows.append(dict(path=str(p),sha256=sha,revision=item.get('revision'),url=item['url'],bytes=p.stat().st_size,records=n,license='Apache-2.0',retained=None))
target=W/'manifests/sources.jsonl'
known={r['path'] for r in rows}
if target.exists():
    rows.extend(r for l in target.open() if (r:=json.loads(l))['path'] not in known)
target.write_text(''.join(json.dumps(r)+'\n' for r in rows))
