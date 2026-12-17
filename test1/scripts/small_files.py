"""Fetch small official mirror artifacts and compare with pinned Hugging Face git/LFS hashes."""
from concurrent.futures import ThreadPoolExecutor
import hashlib
import json
from pathlib import Path
import subprocess
from download import root, dest, meta, repo
mirror={r['Name']: r for r in json.loads((root/'cache/ms-files.json').read_text())['Data']['Files']}
def fetch(item):
    name=item['rfilename']
    if name.startswith('.') or name.endswith('.safetensors') or (dest/name).exists():
        return
    r=mirror[name]
    path=dest/(name+'.ms')
    uri='https://modelscope.cn/models/'+repo+'/resolve/'+r['Revision']+'/'+name
    subprocess.run(['curl','-fsSL','--retry','3','--max-time','90','-o',str(path),uri],check=True)
    data=path.read_bytes()
    assert len(data)==item['size']
    if 'lfs' in item:
        assert hashlib.sha256(data).hexdigest()==item['lfs']['sha256']
    else:
        assert hashlib.sha1(f'blob {len(data)}\0'.encode()+data).hexdigest()==item['blobId']
    path.replace(dest/name)
with ThreadPoolExecutor(4) as pool:
    list(pool.map(fetch,meta['files']))
