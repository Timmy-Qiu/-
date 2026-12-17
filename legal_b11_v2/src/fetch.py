"""Acquire pinned public research sources and validate each download before promotion."""
import concurrent.futures as cf
import hashlib
import json
import os
from pathlib import Path
import time
import zipfile
import requests
import pyarrow.parquet as pq

W = Path(os.environ['W'])
def download(url, dest, digest=None, algorithm='sha256', validator=None):
    dest.parent.mkdir(parents=True, exist_ok=True)
    partial = dest.with_name(dest.name+'.part')
    def check(p):
        if digest:
            with p.open('rb') as f:
                assert hashlib.file_digest(f,algorithm).hexdigest()==digest, 'checksum mismatch'
        if validator:
            if validator(p) is False:raise ValueError("source failed structural verification")
        with p.open('rb') as f:
            prefix=f.read(150).strip().lower()
        assert prefix and not prefix.startswith((b'<!doctype',b'<html',b'version https://git-lfs'))
    if dest.exists():
        try:check(dest);return
        except (AssertionError,ValueError,zipfile.BadZipFile,OSError):
            pass  # Replace corrupted downloads only after a valid new file is available.
    for attempt in range(4):
        try:
            with requests.get(url,stream=True,timeout=(10,60)) as r:
                r.raise_for_status()
                with partial.open('wb') as f:
                    for chunk in r.iter_content(1024*1024): f.write(chunk)
            check(partial)
            partial.replace(dest)
            return
        except Exception as e:
            if attempt==3 or getattr(getattr(e,'response',None),'status_code',None) in (401,403):
                raise RuntimeError(f'{dest.name} {type(e).__name__} HTTP {getattr(getattr(e,"response",None),"status_code",None)}') from None
            time.sleep(2**attempt)
def archive(p):
    with zipfile.ZipFile(p) as z:
        assert z.testzip() is None
def hf(name,repo,rev,folders,predicate):
    base=f'https://huggingface.co/datasets/{repo}'
    out=W/'raw'/name
    download(f'{base}/resolve/{rev}/README.md',out/'README.md')
    for folder in folders:
        r=requests.get(f'https://huggingface.co/api/datasets/{repo}/tree/{rev}/{folder}',timeout=30)
        r.raise_for_status()
        items=[i for i in r.json() if i['type']=='file' and predicate(i['path'])]
        assert items
        for item in items:
            path=item['path']
            download(f'{base}/resolve/{rev}/{path}',out/path,item.get('lfs',{}).get('oid'),
                     validator=(lambda p: pq.ParquetFile(p).metadata.num_rows>0) if path.endswith('.parquet') else None)
def cases():
    base='https://huggingface.co/datasets/wgqq/legalagent-corpus-snapshot/resolve/e625d80181a8fa006e8c474aa57ef1e24a572dc4/'
    out=W/'raw/cases'
    for name in ['README.md','DATA-MANIFEST.json']: download(base+name,out/name)
    items=[i for i in json.loads((out/'DATA-MANIFEST.json').read_text())['files'] if i['corpus']=='cases']
    assert len(items)==5580
    def one(i):
        path=i['path']
        assert path==f'workspace/cases/{i["sha256"]}.md'
        download(base+path,out/path,i['sha256'])
    with cf.ThreadPoolExecutor(3) as pool:
        for _ in pool.map(one,items): pass
def cmmlu():
    url='https://huggingface.co/datasets/haonan-li/cmmlu/resolve/efcc940752ea4a1ea94d2727f11f83858d64fc8e/'
    download(url+'README.md',W/'raw/cmmlu/README.md')
    download(url+'cmmlu_v1_0_1.zip',W/'raw/cmmlu/cmmlu.zip',validator=archive)
jobs={
 'cmmlu':cmmlu,
 'summary':lambda:download('https://zenodo.org/records/11057826/files/cail2020_sfzy_big.zip?download=1',W/'raw/summary/cail2020_sfzy_big.zip','773bf5de1b131c4202c65da95d915d2e','md5',archive),
 'LawBench':lambda:download('https://codeload.github.com/open-compass/LawBench/zip/e30981bb3ff54c41571f222e0b23e92d27375388',W/'raw/LawBench/release.zip',validator=archive),
 'cail':lambda:hf('cail','polinaeterna/cail2018','b215fb785407b96bee3a1d157e5ea5ea659f0d72',['data'],lambda p:'exercise_contest' in p),
 'fuzi':lambda:hf('fuzi','SDUIRLab/fuzi-mingcha-v1_0-data','3dd37a51cefd84a9ce4bef89282e36ba6161d9fe',['hanfei','lawGPT_zh','case_retrieval'],lambda p:p.endswith('.jsonl')),
 'cases':cases}
if __name__=='__main__':
    import sys
    selected=sys.argv[1:] or list(jobs)
    failed=[]
    with cf.ThreadPoolExecutor(3) as pool:
        futures={pool.submit(jobs[k]):k for k in selected}
        for result in cf.as_completed(futures):
            key=futures[result]
            try: result.result(); print(key,'DONE',flush=True)
            except Exception as e: print(key,'FAILED',str(e) if type(e) is RuntimeError else type(e).__name__,flush=True); failed.append(key)
    sys.exit(bool(failed))
