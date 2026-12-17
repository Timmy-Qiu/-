"""Build isolated full-text CPT data; never write to original experiment trees."""
import argparse, bisect, collections, hashlib, json, os, re, tarfile, time, unicodedata, urllib.request, zipfile
from pathlib import Path
import numpy as np
import pyarrow.parquet as pq
from transformers import AutoTokenizer

PROJECT=Path('/projects/qty')
RUN=PROJECT/'cpt_fulltext_v1'
REV='f48860eb19ffa7e40b5a9f914e1aebaa094cd676'
SEED=20261210
MAX_LENGTH=1024

def dump(path,obj):
    path.parent.mkdir(parents=True,exist_ok=True)
    path.write_text(json.dumps(obj,ensure_ascii=False,indent=2)+'\n',encoding='utf-8')
def sha(path):
    h=hashlib.sha256()
    with path.open('rb') as f:
        for b in iter(lambda:f.read(4*1024*1024),b''): h.update(b)
    return h.hexdigest()
def norm(s): return re.sub(r'\W+','',unicodedata.normalize('NFKC',s),flags=re.UNICODE)
def family(s):
    s=unicodedata.normalize('NFKC',s)
    s=re.sub(r'\([^)]*\)|（[^）]*）|\[[^]]*\]|【[^】]*】','',s)
    return norm(s)
def jsonlines(path):
    with path.open(encoding='utf-8') as f:
        for line in f:
            if line.strip(): yield json.loads(line)
def protected_paths():
    roots=[PROJECT/'reports',PROJECT/'shared/manifests',PROJECT/'shared/scripts']
    files=[PROJECT/'README.md']
    for name in ('test1','test2','test3'):
        base=PROJECT/name
        roots += [base/d for d in ('configs','reports','results','scripts','checkpoints','time_control')]
    roots += [PROJECT/'test1/data'/d for d in ('prepared_v1','b11','public_law_sft','npc_sft')]
    for root in roots:
        if root.exists(): files.extend(p for p in root.rglob('*') if p.is_file() and '__pycache__' not in p.parts)
    return sorted(set(files))
def snapshot():
    target=RUN/'audit/original_files.json'
    if target.exists(): return json.loads(target.read_text())
    result={str(p.relative_to(PROJECT)):dict(bytes=p.stat().st_size,sha256=sha(p)) for p in protected_paths()}
    dump(target,result)
    print('Original experiment snapshot:',len(result),'files',flush=True)
    return result

class Matcher:
    def __init__(self,patterns):
        self.go=[{}]; self.fail=[0]; self.hit=[False]
        for pattern in sorted(set(patterns)):
            state=0
            for ch in pattern:
                if ch not in self.go[state]:
                    self.go[state][ch]=len(self.go); self.go.append({});self.fail.append(0);self.hit.append(False)
                state=self.go[state][ch]
            self.hit[state]=True
        queue=collections.deque(self.go[0].values())
        while queue:
            state=queue.popleft()
            for ch,nxt in self.go[state].items():
                queue.append(nxt); f=self.fail[state]
                while f and ch not in self.go[f]: f=self.fail[f]
                self.fail[nxt]=self.go[f].get(ch,0)
                self.hit[nxt] |= self.hit[self.fail[nxt]]
    def contains(self,text):
        state=0
        for ch in text:
            while state and ch not in self.go[state]: state=self.fail[state]
            state=self.go[state].get(ch,0)
            if self.hit[state]: return True
        return False

def get_archive():
    target=RUN/'raw/structured-laws.tar.gz'
    url=f'https://codeload.github.com/lttxzmj/chinese-law-dataset/tar.gz/{REV}'
    if not target.exists():
        target.parent.mkdir(parents=True,exist_ok=True)
        with urllib.request.urlopen(url,timeout=120) as src, target.with_suffix('.partial').open('wb') as dst:
            while b:=src.read(1024*1024): dst.write(b)
        target.with_suffix('.partial').replace(target)
    dump(RUN/'raw/structured_source.json',dict(url=url,revision=REV,bytes=target.stat().st_size,sha256=sha(target),license='CC0-1.0 for compilation; third-party corpus',retrieved_utc=time.strftime('%Y-%m-%dT%H:%M:%SZ',time.gmtime())))
    return target

def chunks(body,title,tok):
    prefix=title+'\n'
    prefix_count=len(tok.encode(prefix,add_special_tokens=False))
    encoded=tok(body,add_special_tokens=False,return_offsets_mapping=True)
    ends=[end for start,end in encoded['offset_mapping']]
    char_start=0
    while char_start<len(body):
        first=bisect.bisect_right(ends,char_start)
        last=min(len(ends),first+MAX_LENGTH-prefix_count-8)
        char_end=ends[last-1] if last>first else min(len(body),char_start+32)
        if char_end<len(body):
            boundary=body.rfind('\n',char_start+int((char_end-char_start)*0.6),char_end)
            if boundary>char_start: char_end=boundary+1
        while True:
            text=prefix+body[char_start:char_end]
            ids=tok.encode(text,add_special_tokens=False)
            if len(ids)+1<=MAX_LENGTH: break
            char_end-=max(1,(char_end-char_start)//20)
        assert char_end>char_start
        yield char_start,char_end,text,ids
        char_start=char_end

def signature(ids):
    a=np.asarray(ids,dtype=np.uint64)
    if len(a)<3: return 0
    with np.errstate(over='ignore'):
        h=(a[:-2]+np.uint64(1))*np.uint64(0x9E3779B185EBCA87) ^ (a[1:-1]+np.uint64(1))*np.uint64(0xC2B2AE3D27D4EB4F) ^ (a[2:]+np.uint64(1))*np.uint64(0x165667B19E3779F9)
        h ^= h>>np.uint64(33); h *= np.uint64(0xff51afd7ed558ccd); h ^= h>>np.uint64(33)
    h=np.unique(h)
    bits=np.unpackbits(h.view(np.uint8).reshape(-1,8),axis=1)
    selected=(bits.sum(axis=0)*2>=len(h)).astype(np.uint8)
    return int.from_bytes(np.packbits(selected).tobytes(),'little')
def shingles(s): return {s[i:i+5] for i in range(max(0,len(s)-4))}

def build():
    RUN.mkdir(parents=True,exist_ok=True)
    snapshot()
    if (RUN/'data/stats.json').exists(): raise RuntimeError('Data already prepared; use verify, do not overwrite frozen outputs')
    archive=get_archive()
    original=next((PROJECT/'test1/data/chinese_law_and_regulations/data').glob('*.parquet'))
    rows=pq.read_table(original).to_pylist()
    protected_ids=set()
    for split in ('val','test'):
        protected_ids.update(q['doc'] for q in jsonlines(PROJECT/f'shared/splits/{split}.jsonl') if q.get('doc'))
    old_docs=list(jsonlines(PROJECT/'shared/splits/documents.jsonl'))
    excluded_families={family(d['title']) for d in old_docs if d['id'] in protected_ids}
    forbidden_text=[norm(d['text']) for d in old_docs if d['id'] in protected_ids]
    forbidden_text += [norm(r['content'] or '') for r in rows if family(r['title']) in excluded_families]
    patterns=[]
    for text in forbidden_text:
        patterns += [text[i:i+64] for i in range(0,max(0,len(text)-63),128)]
        if len(text)>=64: patterns.append(text[-64:])
    # Public statutes are allowed in B11; published dev QUESTIONS are never training documents.
    with zipfile.ZipFile(PROJECT/'test1/data/stard/release.zip') as z:
        base='STARD-main/data/'
        dev={int(l.split(b'\t')[0]) for l in z.read(base+'example/dev.query.txt').splitlines()}
        questions=[norm(q['问题']) for q in json.loads(z.read(base+'queries.json')) if q['query_id'] in dev]
    patterns += [q for q in questions if len(q)>=16]
    matcher=Matcher(patterns)
    dump(RUN/'audit/isolation_rules.json',dict(old_protected_doc_ids=sorted(protected_ids),old_protected_title_families=sorted(excluded_families),forbidden_patterns=sorted(set(patterns)),stard_dev_question_count=len(questions),policy='Exclude old metadata val/test law title families plus sampled 64-character spans of their full bodies; reject full documents matching spans or dev question strings >=16 normalized characters. B11 permits public statutes, never heldout questions/answers. New CPT validation is title-grouped 5%.'))
    counts=collections.Counter(); sources=collections.Counter(); candidates=[]
    def add(title,body,source,origin,**meta):
        counts['input_'+source]+=1
        title=unicodedata.normalize('NFKC',str(title)).strip()
        body=unicodedata.normalize('NFKC',str(body or ''))
        body=re.sub(r'<[^>]+>',' ',body)
        body=re.sub(r'[ \t\u3000]+',' ',body)
        body=re.sub(r'\n{3,}','\n\n',body).strip()
        f=family(title)
        if not f or len(norm(body))<80: counts['reject_empty_or_short']+=1;return
        if f in excluded_families: counts['reject_old_title']+=1;return
        if '\ufffd' in body or re.search(r'(?<!\d)1[3-9]\d{9}(?!\d)|(?<!\d)\d{17}[\dXx](?!\d)|[\w.+-]+@[\w.-]+\.[A-Za-z]{2,}',body): counts['reject_quality_or_pii']+=1;return
        n=norm(body)
        if matcher.contains(n): counts['reject_protected_span_or_question']+=1;return
        meta={k:('' if v is None or str(v) in ('None','NaT','nan') else v) for k,v in meta.items()}
        candidates.append(dict(title=title,body=body,source=source,origin=origin,family=f,**meta))
    for i,r in enumerate(rows):
        if r['status']!='有效': counts['reject_original_status']+=1;continue
        add(r['title'],r['content'],'existing_regulations',f'{original.relative_to(PROJECT)}#row={i}',publish_date=str(r['publish_date'])[:10],effective_date=str(r['effective_date'])[:10],office=str(r['office']))
    with tarfile.open(archive) as tar:
        for member in sorted(tar.getmembers(),key=lambda m:m.name):
            parts=member.name.split('/')
            if len(parts)!=3 or parts[1] not in ('laws','guiding-cases','gazette-cases') or not parts[2].endswith('.json') or parts[2]=='index.json': continue
            obj=json.load(tar.extractfile(member))
            if not isinstance(obj,dict): continue
            if parts[1]=='laws':
                if obj.get('status') not in ('effective',): counts['reject_structured_status']+=1;continue
                body='\n'.join(a.get('displayNumber','')+' '+a.get('text','') for a in obj.get('articles',[]))
                add(obj.get('title',''),body,'structured_laws',member.name,publish_date=obj.get('promulgationDate',''),effective_date=obj.get('effectiveDate',''),office=obj.get('issuingAuthority',''),source_url=obj.get('sourceUrl',''))
            else:
                sections=[]
                for key in ('gist','facts','result','reasoning','content','body','text'):
                    val=obj.get(key)
                    if isinstance(val,list): val='\n'.join(x for x in val if isinstance(x,str))
                    if isinstance(val,str) and val.strip(): sections.append(key+'\n'+val.strip())
                add(obj.get('title',obj.get('id','')),'\n\n'.join(sections),'structured_cases',member.name,source_url=obj.get('sourceUrl',''))
    # One representative per normalized law title, favor latest date then longest full text.
    by_family={}
    for d in candidates:
        old=by_family.get(d['family'])
        if old is None or (d.get('publish_date',''),len(d['body']))>(old.get('publish_date',''),len(old['body'])): by_family[d['family']]=d
    counts['title_family_duplicates']=len(candidates)-len(by_family)
    seen_body=set(); docs=[]
    for fam,d in sorted(by_family.items()):
        h=hashlib.sha256(norm(d['body']).encode()).hexdigest()
        if h in seen_body: counts['document_exact_duplicates']+=1;continue
        seen_body.add(h)
        d['id']='cpt-'+hashlib.sha256((fam+'|'+h).encode()).hexdigest()[:20]
        d['split']='validation' if int(hashlib.sha256((str(SEED)+fam).encode()).hexdigest()[:8],16)%100<5 else 'train'
        d['body_sha256']=h
        if d['source']!='structured_cases':
            fields=[('公布日期',d.get('publish_date','')),('施行日期',d.get('effective_date','')),('发布机关',d.get('office',''))]
            header='\n'.join(label+' '+str(value) for label,value in fields if value and str(value) not in ('None','NaT','nan'))
            d['body']=(header+'\n' if header else '')+d['body']
        docs.append(d)
    tok=AutoTokenizer.from_pretrained(PROJECT/'test1/models/Qwen3.5-27B',local_files_only=True)
    assert tok.is_fast
    out=RUN/'data';out.mkdir(parents=True,exist_ok=True)
    files={s:(out/(s+'.jsonl')).open('w',encoding='utf-8') for s in ('train','validation')}
    docfile=(out/'documents.jsonl').open('w',encoding='utf-8')
    rejects=(RUN/'audit/chunk_dedup.jsonl').open('w',encoding='utf-8')
    lsh=collections.defaultdict(list); exact={}; retained=[]
    summary=collections.defaultdict(collections.Counter)
    # Validation first: any duplicates encountered in training are removed from training.
    docs.sort(key=lambda d:(d['split']!='validation',d['id']))
    try:
        for i,d in enumerate(docs):
            sources[d['source']]+=1
            docfile.write(json.dumps(d,ensure_ascii=False)+'\n')
            last=0
            for number,(start,end,text,ids) in enumerate(chunks(d['body'],d['title'],tok)):
                assert start==last;last=end
                n=norm(text); h=hashlib.sha256(n.encode()).hexdigest()
                cid=d['id']+f'-{number:05d}'
                counts['chunks_before_dedup']+=1;counts['tokens_before_dedup']+=len(ids)+1
                parent=exact.get(h); reason='exact'
                sig=signature(ids)
                if parent is None and len(n)>=100:
                    possible=set()
                    for b in range(4): possible.update(lsh[(b,(sig>>(16*b))&65535)])
                    a=None
                    for j in possible:
                        old=retained[j]
                        if (sig^old['sig']).bit_count()>3: continue
                        if abs(len(n)-len(old['norm']))>0.15*max(len(n),len(old['norm'])):continue
                        if a is None:a=shingles(n)
                        z=shingles(old['norm']); sim=len(a&z)/max(1,len(a|z))
                        if sim>=0.9: parent=old['id'];reason='near_simhash_hamming3_jaccard90';break
                if parent is not None:
                    counts['chunks_removed_'+reason]+=1
                    rejects.write(json.dumps(dict(id=cid,duplicate_of=parent,reason=reason,split=d['split']))+'\n');continue
                row=dict(id=cid,document_id=d['id'],title=d['title'],family=d['family'],source=d['source'],origin=d['origin'],split=d['split'],char_start=start,char_end=end,text=text,token_count=len(ids)+1,causal_targets=len(ids),text_sha256=hashlib.sha256(text.encode()).hexdigest(),dedup_sha256=h)
                files[d['split']].write(json.dumps(row,ensure_ascii=False)+'\n')
                summary[d['split']]['chunks']+=1;summary[d['split']]['tokens_including_eos']+=len(ids)+1;summary[d['split']]['causal_targets']+=len(ids);summary[d['split']]['body_characters_retained']+=end-start
                summary[d['split']]['source_tokens_'+d['source']]+=len(ids)+1
                index=len(retained);retained.append(dict(id=cid,sig=sig,norm=n))
                exact[h]=cid
                for b in range(4):lsh[(b,(sig>>(16*b))&65535)].append(index)
            assert last==len(d['body']),('body truncation',d['id'])
            summary[d['split']]['documents']+=1
            if i%250==0: print(f'Processed {i}/{len(docs)} documents; kept {len(retained)} chunks',flush=True)
    finally:
        for f in [*files.values(),docfile,rejects]: f.close()
    stats=dict(version=1,seed=SEED,max_length=MAX_LENGTH,tokenizer=str(PROJECT/'test1/models/Qwen3.5-27B'),tokenizer_vocab_sha256=sha(PROJECT/'test1/models/Qwen3.5-27B/tokenizer.json'),structured_revision=REV,raw_regulation_rows=len(rows),document_sources=dict(sources),filters=dict(counts),splits={k:dict(v) for k,v in summary.items()},original_source=dict(path=str(original),sha256=sha(original)),notes=['Token counts use actual Qwen tokenizer, include one EOS per chunk; causal targets exclude one initial input position per chunk.','No source document is truncated; dropped duplicate chunks are logged.','Near dedup uses token-trigram SimHash candidate retrieval (4x16 bits, Hamming<=3), then normalized character 5-gram Jaccard>=0.90; not an exhaustive semantic deduplicator.','Documents in counts include documents whose all chunks might be removed by global dedup.','PII rules cover numeric phone/ID/email patterns only; names and addresses may remain in public cases.'])
    dump(out/'stats.json',stats)
    dump(out/'manifest.json',{p.name:dict(bytes=p.stat().st_size,sha256=sha(p)) for p in out.iterdir() if p.is_file() and p.name!='manifest.json'})
    print(json.dumps(stats,ensure_ascii=False,indent=2),flush=True)

def verify():
    expected=json.loads((RUN/'audit/original_files.json').read_text())
    changed=[rel for rel,val in expected.items() if not (PROJECT/rel).exists() or sha(PROJECT/rel)!=val['sha256']]
    assert not changed,changed
    manifest=json.loads((RUN/'data/manifest.json').read_text())
    for name,val in manifest.items(): assert sha(RUN/'data'/name)==val['sha256'],name
    rules=json.loads((RUN/'audit/isolation_rules.json').read_text());matcher=Matcher(rules['forbidden_patterns'])
    groups={}; hashes=set(); totals={}; source_ids=set()
    for d in jsonlines(RUN/'data/documents.jsonl'):
        assert d['family'] not in rules['old_protected_title_families']
        assert not matcher.contains(norm(d['body'])),d['id']
        source_ids.add(d['id'])
    for split in ('train','validation'):
        families=set();c=t=0
        for q in jsonlines(RUN/f'data/{split}.jsonl'):
            assert q['document_id'] in source_ids
            assert q['split']==split
            assert q['token_count']<=MAX_LENGTH
            assert q['text_sha256']==hashlib.sha256(q['text'].encode()).hexdigest()
            assert q['dedup_sha256'] not in hashes
            hashes.add(q['dedup_sha256']);families.add(q['family']);c+=1;t+=q['token_count']
        groups[split]=families;totals[split]=dict(chunks=c,tokens=t)
    assert groups['train'].isdisjoint(groups['validation'])
    stats=json.loads((RUN/'data/stats.json').read_text())
    for split,t in totals.items():
        assert t['chunks']==stats['splits'][split]['chunks']
        assert t['tokens']==stats['splits'][split]['tokens_including_eos']
    report=dict(original_files_unchanged=len(expected),manifest_hashes_verified=len(manifest),old_test_title_overlap=0,protected_text_matches=0,new_train_validation_title_overlap=0,exact_chunk_duplicates=0,totals=totals)
    dump(RUN/'audit/verification.json',report)
    print(json.dumps(report,ensure_ascii=False,indent=2),flush=True)
if __name__=='__main__':
    p=argparse.ArgumentParser();p.add_argument('action',choices=['build','verify']);a=p.parse_args()
    build() if a.action=='build' else verify()
