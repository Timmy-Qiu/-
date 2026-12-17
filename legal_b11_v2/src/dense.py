"""Encode public law passages and train-only case supplements with restartable shards."""
import argparse,json,os,sqlite3,time
from pathlib import Path
import numpy as np,torch,faiss
from transformers import AutoModel,AutoTokenizer,AutoModelForSequenceClassification
from pack import W,digest
from retrieve import search,canonical
from laws import sha
def config(corpus):
    case=corpus=='laws_cases'
    return ('laws_all_cases_bm25.sqlite','bm25_all_cases') if case else ('laws_all_bm25.sqlite','bm25_archive')
class Encoder:
    def __init__(self):
        path=W/'raw/bge-m3';self.tok=AutoTokenizer.from_pretrained(path,local_files_only=True)
        self.model=AutoModel.from_pretrained(path,local_files_only=True,dtype=torch.float16).eval().cuda()
    @torch.inference_mode()
    def encode(self,texts):
        x=self.tok(texts,padding=True,truncation=True,max_length=512,return_tensors='pt').to('cuda')
        hidden=self.model(**x).last_hidden_state[:,0].float()
        return torch.nn.functional.normalize(hidden,p=2,dim=1).cpu().numpy()
def encode(corpus):
    filename,meta=config(corpus);dbpath=W/'indexes'/filename
    info=json.loads((W/f'manifests/{meta}.json').read_text());assert info['index_sha256']==digest(dbpath)
    rev=(W/'manifests/bge-m3.revision').read_text().strip()
    enc=Encoder();dim=enc.model.config.hidden_size
    db=sqlite3.connect(f'file:{dbpath}?mode=ro',uri=True)
    # laws_cases is a checked append to laws; encode only new case chunks.
    shards=W/'indexes/dense'/sha(info['index_sha256']+rev+digest(Path(__file__)))[:16];shards.mkdir(parents=True,exist_ok=True)
    out=shards/'flat.faiss';manifest=shards/'complete.json'
    if manifest.exists() and json.loads(manifest.read_text())['sha256']==digest(out):return
    if corpus=='laws_cases':
        parent=json.loads((W/'manifests/dense_laws.json').read_text())
        assert info['parent_sha256']==parent['sqlite_hash'] and parent['revision']==rev
        index=faiss.read_index(parent['path']);offset=index.ntotal
    else:index=faiss.IndexFlatIP(dim);offset=0
    total=db.execute('SELECT count(*) FROM docs').fetchone()[0];t=time.perf_counter()
    for start in range(offset,total,1024):
        p=shards/f'{start:08d}.npy'
        if not p.exists():
            texts=[(name+'\n'+body) for name,body in db.execute('SELECT name,body FROM docs WHERE id>? AND id<=? ORDER BY id',(start,start+1024))]
            bs=16;vecs=[]
            for j in range(0,len(texts),bs):vecs.append(enc.encode(texts[j:j+bs]))
            vec=np.concatenate(vecs);assert np.isfinite(vec).all()
            temp=p.with_suffix('.part')
            with temp.open('wb') as f:np.save(f,vec)
            temp.replace(p)
        vec=np.load(p);assert vec.shape==(min(total-start,1024),dim) and np.allclose(np.linalg.norm(vec,axis=1),1,atol=1e-4)
        index.add(vec)
        print(json.dumps(dict(encoded=index.ntotal,total=total,new_per_second=(index.ntotal-offset)/(time.perf_counter()-t),peak_gib=torch.cuda.max_memory_allocated()/2**30)),flush=True)
    assert index.ntotal==total
    tmp=out.with_suffix('.part');faiss.write_index(index,str(tmp));tmp.replace(out)
    summary=dict(path=str(out),sha256=digest(out),sqlite_hash=info['index_sha256'],revision=rev,dimension=dim,total=total,normalization='L2',pooling='CLS')
    manifest.write_text(json.dumps(summary));(W/f'manifests/dense_{corpus}.json').write_text(json.dumps(summary,indent=2))
class Retriever:
    def __init__(self,corpus,rerank=True):
        filename,_=config(corpus)
        self.db=sqlite3.connect(f'file:{W}/indexes/{filename}?mode=ro',uri=True)
        meta=json.loads((W/f'manifests/dense_{corpus}.json').read_text());self.index=faiss.read_index(meta['path']);self.encoder=Encoder()
        self.reranker=None
        if rerank:
            path=W.parent/'test1/models/bge-reranker-base'
            self.tok=AutoTokenizer.from_pretrained(path,local_files_only=True);self.reranker=AutoModelForSequenceClassification.from_pretrained(path,local_files_only=True,dtype=torch.float16).cuda().eval()
    @torch.inference_mode()
    def rank(self,q):
        t=time.perf_counter();lexical=search(self.db,q,50);bm_seconds=time.perf_counter()-t;t=time.perf_counter()
        _,ids=self.index.search(self.encoder.encode([q]),50);dense=[]
        for i in ids[0]:
            key,name,body=self.db.execute('SELECT chunk_id,name,body FROM docs WHERE id=?',(int(i)+1,)).fetchone()
            dense.append(dict(chunk_id=key,name=name,body=body))
        dense_seconds=time.perf_counter()-t;rrf={};docs={}
        for pool in (lexical,dense):
            for rank,h in enumerate(pool,1):
                k=h['chunk_id'];docs[k]=h;rrf[k]=rrf.get(k,0)+1/(60+rank)
        hybrid=[docs[k] for k in sorted(rrf,key=lambda k:(-rrf[k],k))]
        ranked=dict(bm25=lexical,dense=dense,hybrid=hybrid);times=dict(bm25=bm_seconds,dense=dense_seconds,hybrid=bm_seconds+dense_seconds)
        if self.reranker:
            t=time.perf_counter();short=hybrid[:20];scores=[]
            for j in range(0,len(short),4):
                seq=[(q,h['name']+'\n'+h['body']) for h in short[j:j+4]]
                x=self.tok(seq,padding=True,truncation=True,max_length=512,return_tensors='pt').to('cuda')
                scores.extend(self.reranker(**x).logits.float().flatten().tolist())
            ranked['rerank']=[h for _,h in sorted(zip(scores,short),key=lambda v:-v[0])];times['rerank']=times['hybrid']+time.perf_counter()-t
        return ranked,times
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('--corpus',choices=['laws','laws_cases'],default='laws');encode(a.parse_args().corpus)
