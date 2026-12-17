"""Validate local NPC DOCX exports and reconcile them with the catalog and Parquet snapshot."""
import collections,hashlib,io,json,re,stat,zipfile
import xml.etree.ElementTree as ET
from pathlib import Path
from urllib.parse import urlsplit,parse_qs
from laws import W,norm,family,sha
def checksum(data):return hashlib.sha256(data).hexdigest()
def read_doc(data):
    with zipfile.ZipFile(io.BytesIO(data)) as z:
        info=z.getinfo('word/document.xml')
        assert info.file_size<20_000_000 and not z.testzip()
        root=ET.fromstring(z.read(info))
        lines=[''.join(t.text or '' for t in p.findall('.//{*}t')).strip() for p in root.findall('.//{*}p')]
    return '\n'.join(l for l in lines if l)
def catalog():
    out=collections.defaultdict(list)
    with zipfile.ZipFile(next(W.parent.glob('*.xlsx'))) as z:
        root=ET.fromstring(z.read('xl/worksheets/sheet3.xml'))
        for row in root.findall('.//{*}row')[1:]:
            d={re.sub(r'\d','',c.get('r')):''.join(c.itertext()) for c in row}
            out[family(d['C'])].append(d)
    return out
def documents():
    for p in sorted((W.parent/'data').iterdir()):
        if p.suffix.lower()=='.docx':yield p,p.name,p.read_bytes()
        elif p.suffix.lower()=='.zip':
            with zipfile.ZipFile(p) as z:
                assert sum(i.file_size for i in z.infolist())<1_000_000_000
                for i in z.infolist():
                    assert not (Path(i.filename).is_absolute() or '..' in Path(i.filename).parts or stat.S_ISLNK(i.external_attr>>16))
                    if i.filename.lower().endswith('.docx'):
                        assert i.file_size<32_000_000
                        yield p,i.filename,z.read(i)
def main():
    cat=catalog();old=collections.defaultdict(list)
    for line in (W/'processed/laws_index.jsonl').open():
        d=json.loads(line);old[family(d['title'])].append(d)
    dest=W/'raw/word';dest.mkdir(exist_ok=True)
    output=[];lookup=[];inventory=[];fail=[];seen=set();counts=collections.Counter()
    for archive,name,data in documents():
        item=dict(archive=archive.name,member=name,bytes=len(data),sha256=checksum(data))
        try:
            m=re.fullmatch(r'(.+)_(\d{4})(\d{2})(\d{2})',Path(name).stem);assert m
            title=m[1];date='-'.join(m.groups()[1:]);f=family(title);body=read_doc(data);assert len(norm(body))>=80
            key=sha(norm(body));item['text_sha256']=key
            prev=old.get(f,[]);entries=cat.get(f,[])
            exact=[r for r in entries if r.get('E','')[:10]==date]
            row=exact[0] if len(exact)==1 else {}
            source_id=(parse_qs(urlsplit(row.get('H','')).query).get('id') or [None])[0]
            prior=[r for r in prev if r['version'][:10]==date];same=any(norm(r['text'].split('\n',1)[-1])==norm(body) for r in prev)
            classification='duplicate_word' if key in seen else 'exact_parquet' if same else 'same_title_date_review' if prior else 'additional_revision' if prev else 'additional_title'
            counts[classification]+=1
            item.update(status='ok',reconciliation=classification,matched_catalog_rows=len(exact),title=title,file_date=date,source_id=source_id)
            if key not in seen:
                docid='word-'+key
                output.append(dict(doc=docid,id=docid,source='npc_word',source_id=source_id or key,group_id='lf-'+sha(f),title=title,text=title+'\n'+body,version=date,sha256=key,split='supplement',task='public_statute',parent_ids=[],office=row.get('D'),status=row.get('G'),effective_date=row.get('F'),reconciliation=classification))
                for label,col in [('公布日期','E'),('施行日期','F'),('发布机关','D')]:
                    if row.get(col):lookup.append(dict(id=docid+'-'+col,parent_ids=[docid],prompt=f'根据资料快照，《{title}》的{label}是什么？',answer=row[col],task='historical_lookup'))
                seen.add(key)
        except Exception as e: item.update(status='FAILED',reason=type(e).__name__);fail.append(item)
        inventory.append(item)
    def dump(path,obj):path.write_text(''.join(json.dumps(r,ensure_ascii=False)+'\n' for r in obj))
    dump(dest/'cpt_word.jsonl',output);dump(dest/'lookup_word.jsonl',lookup);dump(W/'manifests/word_members.jsonl',inventory);dump(W/'manifests/word_failures.jsonl',fail)
    extra=[r for r in output if r['reconciliation'] in ('additional_revision','additional_title')]
    dump(W/'processed/word_index_supplement.jsonl',extra)
    manifest=dict(containers={p.name:checksum(p.read_bytes()) for p in sorted((W.parent/'data').iterdir()) if p.is_file()},members=len(inventory),valid=len(inventory)-len(fail),failures=len(fail),unique=len(output),catalog_rows=sum(map(len,cat.values())),matched=sum(r.get('matched_catalog_rows')==1 for r in inventory),lookup_samples=len(lookup),index_supplement=len(extra),classes=counts)
    (W/'manifests/word_import.json').write_text(json.dumps(manifest,ensure_ascii=False,indent=2))
    print(json.dumps(manifest,ensure_ascii=False));assert output and not fail
if __name__=='__main__':main()
