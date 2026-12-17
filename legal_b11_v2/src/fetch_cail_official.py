"""Read official ZIP central directory and fetch small competition files only."""
import io,zipfile,requests,os,re,time,zlib
from pathlib import Path
from fetch import W
url='https://cail.oss-cn-qingdao.aliyuncs.com/CAIL2018_ALL_DATA.zip'
class Remote(io.RawIOBase):
    def __init__(self):
        self.session=requests.Session();r=self.session.head(url,timeout=25);r.raise_for_status()
        self.size=int(r.headers['Content-Length']);self.etag=r.headers['ETag'];self.pos=0
    def tell(self):return self.pos
    def seek(self,n,whence=0):
        self.pos=max(0,n+(self.pos if whence==1 else self.size if whence==2 else 0));return self.pos
    def read(self,n=-1):
        n=min(n if n>=0 else self.size,self.size-self.pos)
        if n<=0:return b''
        end=self.pos+n-1
        for attempt in range(4):
            try:
                r=self.session.get(url,headers={'Range':f'bytes={self.pos}-{end}','If-Match':self.etag},stream=True,timeout=45)
                with r:
                    assert r.status_code==206 and r.headers.get('Content-Range','').startswith(f'bytes {self.pos}-{end}/')
                    data=r.content
                assert len(data)==n;self.pos+=n;return data
            except Exception:
                if attempt==3:raise
                time.sleep(2**attempt)
def main():
    remote=Remote();out=W/'raw/cail_official';out.mkdir(exist_ok=True)
    with zipfile.ZipFile(remote) as z:
        infos=z.infolist()
        (out/'directory.tsv').write_text('\n'.join(f'{i.filename}\t{i.file_size}\t{i.CRC}' for i in infos))
        for i in infos:
            name=i.filename
            if ('exercise' not in name.lower() and 'small' not in name.lower()) or i.is_dir() or i.file_size>1_000_000_000:continue
            dest=out/Path(name).name
            if dest.exists() and dest.stat().st_size==i.file_size:
                crc=0
                with dest.open('rb') as f:
                    for chunk in iter(lambda:f.read(1024*1024),b''):crc=zlib.crc32(chunk,crc)
                if crc==i.CRC:continue
            part=dest.with_suffix('.part');data=z.read(i);part.write_bytes(data);part.replace(dest)
    print(len(infos),remote.etag)
if __name__=='__main__':main()
