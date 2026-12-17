"""Download the MOJ current catalogue and NPC constitution/national statutes snapshot."""
import datetime
import hashlib
import io
import json
import re
import time
import zipfile
from concurrent.futures import ThreadPoolExecutor
from pathlib import Path
from urllib.parse import parse_qs, urlsplit
from lxml import etree
import requests
from bs4 import BeautifulSoup

ROOT = Path(__file__).resolve().parents[1] / 'data/official_laws' / datetime.date.today().isoformat()
NPC = 'https://flk.npc.gov.cn'
MOJ = 'https://xzfg.moj.gov.cn'
ROOT.mkdir(parents=True, exist_ok=True)


def request(url, **kwargs):
    for attempt in range(4):
        try:
            r = requests.request('POST' if 'json' in kwargs else 'GET', url, timeout=35, **kwargs)
            r.raise_for_status()
            return r
        except requests.RequestException:
            if attempt == 3:
                raise
            time.sleep(2 ** attempt)


def npc_catalogue(codes):
    records = []
    for page in range(1, 1000):
        data = request(NPC + '/law-search/search/list', json=dict(searchRange=1, sxrq=[], gbrq=[], searchType=2, sxx=[3], gbrqYear=[], flfgCodeId=codes, zdjgCodeId=[], searchContent='', orderByParam={'order':'-1','sort':''}, pageNum=page, pageSize=50)).json()
        assert data['code'] == 200
        for row in data['rows']:
            i = row['bbbs']
            records.append(dict(source='npc', id=i, title=row['title'], category=row['flxz'], authority=row['zdjgName'], published=row['gbrq'], effective=row['sxrq'], source_status=row['sxx'], url=NPC+'/detail?bbbs='+i))
        if len(records) >= data['total'] or not data['rows']:
            break
    assert len({r['id'] for r in records}) == len(records) == data['total']
    return records


def catalogue():
    records = npc_catalogue([100, 102, 110, 120, 130, 140, 150, 155, 160, 170, 195])
    npc_count = len(records)
    for page in range(1, 1000):
        soup = BeautifulSoup(request(MOJ + '/SearchFront', params={'PageIndex':page}).content,'lxml')
        total = int(soup.select_one('#law-total')['value'])
        for item in soup.select('.searching-results-list > .list-item'):
            link = item.select_one('.title a')
            i = parse_qs(urlsplit(link['href']).query)['LawID'][0]
            def date(selector):
                tag = item.select_one(selector)
                m = re.search(r'\d{4}-\d\d-\d\d', tag.get_text() if tag else '')
                return m[0] if m else None
            records.append(dict(source='moj', id=i, title=link.get_text(strip=True), category='行政法规', published=date('.publish-date'), effective=date('.implemented-date'), url=link['href'], source_status='现行有效目录'))
        if page * 10 >= total:
            break
    assert len({r['id'] for r in records[npc_count:]}) == len(records)-npc_count == total
    return records


def fetch(row):
    folder = ROOT / row['source']
    folder.mkdir(exist_ok=True)
    name = re.sub(r'[/\\\x00-\x1f]', '_', row['title'])[:70] + '_' + row['id']
    path = folder / (name + ('.html' if row['source']=='moj' else '.docx'))
    textpath = folder / (name+'.txt')
    try:
        if row['source']=='moj':
            raw = path.read_bytes() if path.exists() else request(row['url']).content
            soup = BeautifulSoup(raw, 'lxml')
            body = soup.select_one('.text-bottom')
            if not body:
                raise ValueError('正文缺失')
            content = body.get_text('\n', strip=True)
        else:
            if path.exists():
                raw = path.read_bytes()
            else:
                url = request(NPC+'/law-search/download/pc',params={'format':'docx','bbbs':row['id'],'fileId':''}).json()['data']['url']
                raw = request(url).content
            with zipfile.ZipFile(io.BytesIO(raw)) as z:
                doc = etree.fromstring(z.read('word/document.xml'))
            ns = {'w':'http://schemas.openxmlformats.org/wordprocessingml/2006/main'}
            content = '\n'.join(''.join(p.xpath('.//w:t/text()', namespaces=ns)) for p in doc.xpath('//w:body//w:p', namespaces=ns))
        if len(content.strip()) < 30:
            raise ValueError('正文过短')
        path.write_bytes(raw)
        textpath.write_text(content)
        return dict(**row, file=str(path.relative_to(ROOT)), text=str(textpath.relative_to(ROOT)), sha256=hashlib.sha256(raw).hexdigest())
    except Exception as e:
        return dict(**row,error=type(e).__name__+' '+str(e).split('?')[0][:160])


def main():
    cat = ROOT/'catalogue.json'
    if not cat.exists():
        cat.write_text(json.dumps(catalogue(),ensure_ascii=False,indent=2))
    rows = json.loads(cat.read_text())
    print('catalogue', len(rows), flush=True)
    with ThreadPoolExecutor(max_workers=2) as pool, (ROOT/'manifest.jsonl.tmp').open('w') as stream:
        errors = 0
        for n, row in enumerate(pool.map(fetch,rows),1):
            stream.write(json.dumps(row,ensure_ascii=False)+'\n')
            errors += 'error' in row
            if n % 100 == 0:
                print(n, 'errors',errors,flush=True)
    (ROOT/'manifest.jsonl.tmp').replace(ROOT/'manifest.jsonl')
    print('finished',len(rows),'errors',errors,flush=True)
    if errors:
        raise SystemExit(1)


if __name__ == '__main__':
    main()
