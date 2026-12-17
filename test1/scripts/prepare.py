"""Build a version-specific statute benchmark from an immutable source snapshot."""
from collections import Counter
import hashlib
import json
from pathlib import Path
import random
import re
import unicodedata
import zipfile
import pyarrow.parquet as pq

ROOT = Path(__file__).resolve().parents[1]
DATA = ROOT / "data"
OUT = DATA / "prepared_v1"
OUT.mkdir(exist_ok=True)
def digest(s):
    return hashlib.sha256(s.encode()).hexdigest()
def write(name, rows):
    s = ''.join(json.dumps(x,ensure_ascii=False)+'\n' for x in rows)
    p = OUT / (name+'.jsonl')
    if p.exists() and p.read_text()!=s:
        raise RuntimeError(f'frozen file differs: {p}')
    p.write_text(s)
    return dict(n=len(rows),sha256=digest(s))
audit = {}
for rec in json.loads((DATA/'download_manifest.json').read_text()):
    path = DATA/rec['path']
    with path.open('rb') as f:
        h = hashlib.file_digest(f,'sha256').hexdigest()
    assert h == rec['sha256'], path
    info = dict(source=rec['source'],bytes=path.stat().st_size,sha256=h)
    if path.suffix in ('.json','.jsonl'):
        rows = json.loads(path.read_text()) if path.suffix=='.json' else map(json.loads,path.open())
        fields, unique = Counter(),set()
        n = 0
        for r in rows:
            n += 1
            fields.update(r.keys())
            unique.add(digest(str(r.get('input',r.get('query',''))).strip()))
        info.update(records=n,unique_questions=len(unique),fields=fields)
    if path.suffix=='.zip':
        with zipfile.ZipFile(path) as z:
            info.update(entries=len(z.infolist()),bad_member=z.testzip(),license_files=[p for p in z.namelist() if 'license' in p.lower()][:8])
    if path.suffix=='.parquet':
        info['rows']=pq.ParquetFile(path).metadata.num_rows
    audit[rec['path']]=info
(ROOT/'reports/audit.json').write_text(json.dumps(audit,ensure_ascii=False,indent=2))
rows = pq.read_table(next(DATA.glob('*/data/*.parquet'))).to_pylist()
counts = Counter()
groups = {}
for r in rows:
    if r['status']!='有效':
        counts['other_status']+=1
        continue
    title=unicodedata.normalize('NFKC',r['title']).strip()
    family=re.sub(r'\([^)]*\)|\s','',title)
    if not (r['content'] and r['publish_date'] and r['effective_date'] and r['office'] and len(title)<85):
        counts['missing_or_long']+=1
        continue
    if family in groups:
        counts['same_title_family']+=1
        if r['publish_date']<=groups[family]['publish_date']:
            continue
    groups[family]=r
# Sample documents before forming tasks. Exclude near-identical document bodies.
sets={k:[] for k in ('train','val','test')}
seen=set()
for family in sorted(groups,key=digest):
    r=groups[family]
    body=re.sub(r'\s+',' ',r['content']).strip()
    passage=re.search(r'第[一1]条\s*(.{30,220}?。)',body)
    if not passage or re.search(r'1[3-9]\d{9}|\d{17}[\dXx]|[\w.+-]+@[\w.-]+',body):
        counts['pii_or_missing_article']+=1
        continue
    # Conservative near-duplicate check on normalized character shingles in article one.
    art=passage[1]
    grams={art[j:j+5] for j in range(len(art)-4)}
    # Reject documents sharing a long contiguous passage in this benchmark.
    spans={art[j:j+24] for j in range(len(art)-23)}
    if spans & seen:
        counts['near_duplicate_article']+=1
        continue
    group_id=digest(family)
    bucket=int(group_id[-4:],16)%10
    split='test' if bucket==0 else 'val' if bucket==1 else 'train'
    if len(sets[split]) >= {'train':180,'val':16,'test':32}[split]:
        continue
    seen.update(spans)
    docid='F'+group_id[:10]
    title=r['title']
    issued=str(r['publish_date'])[:10]
    effective=str(r['effective_date'])[:10]
    text=f"《{title}》\n公布日期 {issued}\n施行日期 {effective}\n发布机关 {r['office']}\n第一条 {art}"
    sets[split].append(dict(id=docid,title=title,issued=issued,effective=effective,office=r['office'],text=text,group=family))
    if [len(v) for v in sets.values()]==[180,16,32]:
        break
meta={}
docs=sum(sets.values(),[])
meta['documents']=write('documents',docs)
for split,items in sets.items():
    qa=[]
    for i,d in enumerate(items):
        k=i%4
        field=['issued','effective','office',None][k]
        problem=['公布日期是哪一天？用 YYYY-MM-DD 作答。','施行日期是哪一天？用 YYYY-MM-DD 作答。','发布机关是什么？写出资料所列全称。',f'编号为虚构样本{i:04d}的个人申请实际于哪一天获批？'][k]
        answer=d[field] if field else '资料不足'
        if not isinstance(answer,str): raise TypeError(answer)
        qa.append(dict(id=d['id']+'q',doc=d['id'],kind='domain' if field else 'unknown',prompt=f"根据资料快照，《{d['title']}》"+problem,answer=answer))
    if split!='train':
        rng=random.Random(133 if split=='val' else 157)
        for i in range(len(items)//2):
            a,b=rng.sample(range(12,99),2)
            qa.append(dict(id=f'{split}-g{i}',doc=None,kind='general',prompt=f'计算 {a} + {b}，只回答整数。',answer=str(a+b)))
    meta[split]=write(split,qa)
train=sets['train']
meta['cpt']=write('cpt',[dict(doc=d['id'],text=d['text']) for d in train])
prefs=[]
for i,q in enumerate(map(json.loads,(OUT/'train.jsonl').open())):
    if q['kind']=='unknown': rejected='2020-01-01'
    elif i%4 in (0,1): rejected=str(int(q['answer'][:4])+1)+q['answer'][4:]
    else: rejected='资料不足'
    assert rejected!=q['answer']
    prefs.append(dict(**q,chosen=q['answer'],rejected=rejected))
meta['dpo']=write('dpo',prefs)
(ROOT/'configs/data_manifest.json').write_text(json.dumps(dict(files=meta,filters=counts,source_rows=len(rows),families=len(groups)),indent=2))
print(meta)
