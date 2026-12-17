"""Pick a deterministic candidate pool from CAIL official first-stage/train for expanded CPT."""
import collections,heapq,json,struct,zlib,zipfile
from pathlib import Path
from fetch_cail_official import Remote,url
from cail import redact
from laws import W,sha,norm
from benchmarks import write
import requests
def main():
    remote=Remote();dest=W/'raw/cail_official/first_stage_train.jsonl';part=dest.with_suffix('.part')
    with zipfile.ZipFile(remote) as archive:
        info=archive.getinfo('final_all_data/first_stage/train.json')
        if not dest.exists():
            remote.seek(info.header_offset);hdr=remote.read(30)
            assert hdr[:4]==b'PK\x03\x04' and info.compress_type==zipfile.ZIP_DEFLATED
            n,e=struct.unpack_from('<HH',hdr,26);start=info.header_offset+30+n+e;end=start+info.compress_size-1
            decomp=zlib.decompressobj(-15);crc=0;size=0
            with requests.get(url,stream=True,headers={'Range':f'bytes={start}-{end}','If-Match':remote.etag},timeout=(20,120)) as response,part.open('wb') as f:
                assert response.status_code==206 and response.headers['Content-Range'].startswith(f'bytes {start}-{end}/')
                for buf in response.iter_content(1024*1024):
                    data=decomp.decompress(buf);size+=len(data);assert size<=info.file_size
                    crc=zlib.crc32(data,crc);f.write(data)
            assert decomp.eof and size==info.file_size and crc==info.CRC;part.replace(dest)
    seen=set()
    for p in (W/'raw/cail_official').glob('data_*.json'):
        for l in p.open():
            row=json.loads(l);seen.add(sha(norm(redact(row['fact'],row['meta']['criminals']))))
    pool=[];total=0;duplicate=0
    for l in dest.open():
        total+=1;row=json.loads(l);fact=redact(row['fact'],row['meta']['criminals']);s=norm(fact);key=sha(s)
        if len(s)<64 or key in seen:duplicate+=1;continue
        seen.add(key);order=int(sha('7/ext-fact/'+key),16)
        item=(-order,key,total,fact)
        if len(pool)<65000:heapq.heappush(pool,item)
        elif item[0]>pool[0][0]:heapq.heapreplace(pool,item)
    rows=(dict(id='ext-'+key,source='cail_first_stage',source_id=f'train-{idx}',group_id='ext-'+key,split='candidate',task='cpt',text=fact,version=remote.etag,sha256=sha(fact),parent_ids=[]) for _,key,idx,fact in sorted(pool,reverse=True))
    target=W/'processed/extra_facts_candidates.jsonl'
    with target.open('w') as f:
        for r in rows:f.write(json.dumps(r,ensure_ascii=False)+'\n')
    print(json.dumps(dict(total=total,short_or_exact_duplicate=duplicate,candidates=len(pool),status='pending cross-source near-duplicate gate'),ensure_ascii=False))
if __name__=='__main__':main()
