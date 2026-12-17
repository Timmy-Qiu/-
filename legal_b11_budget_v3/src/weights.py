from common import *
def check():
    results={}
    for s in scales:
        base=model(s);m=read(manifest(s));c=read(base.parents[1]/'configs/model.json')
        assert m['revision']==c['revision'] and m['repo']==c['repo']
        files={}
        for n,h in m['files'].items():
            p=base/n
            got=digest(p) if len(h)==64 else hashlib.sha1(f'blob {p.stat().st_size}\0'.encode()+p.read_bytes()).hexdigest()
            assert got==h,(p,h,got)
            files[n]=[p.stat().st_size,p.stat().st_mtime_ns]
        assert {p.name for p in base.glob('*.safetensors')}=={k for k in files if k.endswith('.safetensors')}
        results[s]=dict(manifest=digest(manifest(s)),revision=m['revision'],repo=m['repo'],files=files)
        print(s,m['revision'],len(files))
    save(D/'weights.json',results)
if __name__=='__main__':check()
