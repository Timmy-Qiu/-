"""Build an FTS5 BM25 statute index and measure retrieval on development questions."""
import argparse,collections,json,math,re,sqlite3,time,unicodedata
from pathlib import Path
import jieba
import numpy as np
from transformers import AutoTokenizer
from laws import W,sha,family
from pack import digest
jieba.dt.tmp_dir=str(W/'cache');jieba.dt.cache_file=str(W/'cache/jieba.cache')
ARTICLE=r'第[0-9０-９〇零一二三四五六七八九十百千万两]+条(?:之[0-9〇零一二三四五六七八九十百千万两]+)?'
marker=re.compile(r'(?m)^[\s　>*#]*(?P<article>'+ARTICLE+r')[ \t　：:、.。]*(?=\S)')
def words(text):
    return [t.lower() for t in jieba.cut(text,HMM=False) if re.search(r'[\w\u4e00-\u9fff]',t)] + re.findall(ARTICLE,text)
def canonical(s):
    return re.sub(r'[\s《》]','',unicodedata.normalize('NFKC',s)).removeprefix('中华人民共和国')
def build(mode="index"):
    from shutil import copyfile
    data=W/'processed/laws_index.jsonl';target=W/'indexes/laws_bm25.sqlite';parent=None
    if mode in ('word','cases'):
        parent=target if mode=='word' else W/'indexes/laws_word_bm25.sqlite'
        data=W/('processed/word_index_supplement.jsonl' if mode=='word' else 'splits/rag_cases.jsonl')
        target=W/('indexes/laws_word_bm25.sqlite' if mode=='word' else 'indexes/laws_cases_bm25.sqlite')
    if mode=='archive':
        parent=W/'indexes/laws_word_bm25.sqlite';data=W/'processed/word_historical_supplement.jsonl';target=W/'indexes/laws_all_bm25.sqlite'
    if mode=='all_cases':
        parent=W/'indexes/laws_all_bm25.sqlite';data=W/'splits/rag_cases.jsonl';target=W/'indexes/laws_all_cases_bm25.sqlite'
    temp=target.with_suffix('.part')
    tok_path=W/'raw/bge-m3'
    tok=AutoTokenizer.from_pretrained(tok_path,local_files_only=True)
    if temp.exists():temp.unlink()
    if parent:copyfile(parent,temp)
    db=sqlite3.connect(temp)
    if not parent:db.executescript('PRAGMA journal_mode=OFF; PRAGMA synchronous=OFF; CREATE TABLE docs(id INTEGER PRIMARY KEY,chunk_id TEXT,source_id TEXT,name TEXT,body TEXT,version TEXT,status TEXT,effective_date TEXT); CREATE VIRTUAL TABLE idx USING fts5(terms,content="");')
    n=db.execute('SELECT coalesce(max(id),0) FROM docs').fetchone()[0]
    initial=n
    for line in data.open():
        d=json.loads(line)
        case=mode in ('cases','all_cases')
        if case:
            assert d['source']=='cases' and d['split']=='train'
            d.update(title='案例要旨',version=d['version'],status='资料快照',effective_date=None)
        text=d['text'] if case else d['text'].split('\n',1)[-1]
        marks=[] if case else list(marker.finditer(text))
        spans=[(m.group('article'),m.start('article'),marks[i+1].start() if i+1<len(marks) else len(text)) for i,m in enumerate(marks)] or [('',0,len(text))]
        for art,start,end in spans:
            body=text[start:end].strip()
            if not body:continue
            name=('[案例]'+d['id']) if case else family(d['title'])+art
            enc=tok(body,add_special_tokens=False,return_offsets_mapping=True,verbose=False)['offset_mapping']
            for j in range(0,len(enc),400):
                segment=body[enc[j][0]:enc[min(j+450,len(enc))-1][1]]
                n+=1;key=sha(f'{d["id"]}/{start}/{j}')
                db.execute('INSERT INTO docs VALUES (?,?,?,?,?,?,?,?)',(n,key,d['id'],name,segment,d['version'],d['status'],d['effective_date']))
                db.execute('INSERT INTO idx(rowid,terms) VALUES (?,?)',(n,' '.join(words(name+' '+segment)+[name,art])))
                if j+450>=len(enc):break
        if n and n%5000<10:print('chunks',n,flush=True)
    db.commit();db.close();temp.replace(target)
    (W/'manifests'/('bm25.json' if mode=='index' else f'bm25_{mode}.json')).write_text(json.dumps(dict(documents=n,added_chunks=n-initial,parent_sha256=digest(parent) if parent else None,input_sha256=digest(data),index_sha256=digest(target),method='SQLite FTS5 BM25 + jieba HMM off',k1=1.2,b=.75,chunk_tokens=450,overlap=50,tokenizer='BAAI/bge-m3'),indent=2))
def search(db,q,k):
    tokens=list(dict.fromkeys(words(q)))
    if not tokens:return []
    match=' OR '.join('"'+s.replace('"','""')+'"' for s in tokens[:180])
    return [dict(chunk_id=h,name=name,body=body,score=-v) for h,name,body,v in db.execute('SELECT d.chunk_id,d.name,d.body,idx.rank FROM idx JOIN docs d ON d.id=idx.rowid WHERE idx MATCH ? ORDER BY idx.rank LIMIT ?', (match,k))]
def dev():
    db=sqlite3.connect(f'file:{W}/indexes/laws_bm25.sqlite?mode=ro',uri=True);rows=[];scores=[]
    for l in (W/'splits/stard_development.jsonl').open():
        r=json.loads(l)
        if r['split']!='dev':continue
        t=time.perf_counter();rank=search(db,r['question'],50);dt=time.perf_counter()-t
        names=list(dict.fromkeys(canonical(h['name']) for h in rank));gold=set(map(canonical,r['gold']))
        rec={'id':r['id'],'latency_s':dt,'ranked_ids':[x['chunk_id'] for x in rank]}
        metrics={f'{m}@{k}':(int(bool(gold.intersection(names[:k]))) if m=='hit' else len(gold.intersection(names[:k]))/len(gold)) for k in [1,3,5,10] for m in ['hit','recall']}
        metrics['mrr@10']=next((1/i for i,s in enumerate(names[:10],1) if s in gold),0)
        metrics['ndcg@10']=sum((s in gold)/math.log2(i+2) for i,s in enumerate(names[:10]))/sum(1/math.log2(i+2) for i in range(min(10,len(gold))))
        rows.append(dict(**rec,**metrics));scores.append(metrics)
    (W/'results/bm25_dev.jsonl').write_text(''.join(json.dumps(r)+'\n' for r in rows))
    (W/'results/bm25_dev_summary.json').write_text(json.dumps(dict(n=len(rows),**{k:np.mean([s[k] for s in scores]) for k in scores[0]}),indent=2))
if __name__=='__main__':
    a=argparse.ArgumentParser();a.add_argument('stage',choices=['index','word','cases','archive','all_cases','dev']);s=a.parse_args().stage
    dev() if s=='dev' else build(s)
