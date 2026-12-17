"""Build the mixed retrieval index from verified NPC texts and the STARD release."""
import hashlib
import json
import re
from collections import Counter
from pathlib import Path

import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from common import ROOT
from public_law import INDEX

SNAPSHOT = ROOT / 'data/official_laws/2026-12-09'
MIXED = ROOT / 'indexes/npc_stard.joblib'
NUM = '零〇一二三四五六七八九十百千万两'
ARTICLE = rf'第[{NUM}]+条(?:之[{NUM}]+)?'
START = re.compile(rf'^({ARTICLE})(?=\s|【|$)')
HEADING = re.compile(rf'^第[{NUM}]+(?:分编|编|章|节)\s')
CITATION = re.compile(rf'(第[{NUM}0-9]+条(?:之[{NUM}0-9]+)?)')


def arabic(match):
    digits = '零一二三四五六七八九'
    n = int(match[0])
    if not 0 < n < 10000:
        return match[0]
    result = ''
    for i, d in enumerate(str(n)):
        pos = len(str(n)) - i - 1
        if d == '0':
            if pos and not result.endswith('零'):
                result += '零'
        else:
            result += digits[int(d)] + ('', '十', '百', '千')[pos]
    return re.sub('^一十','十',result.rstrip('零'))


def key(name):
    return re.sub(r'[《》\s]|中华人民共和国|（[^）]*修正[^）]*）', '', name)


def sections(text):
    label, body = '', []
    for raw in text.splitlines():
        line = raw.strip()
        if not line:
            continue
        m = START.match(line)
        if m or HEADING.match(line):
            if body:
                yield label, '\n'.join(body)
            label, body = (m[1], [line[m.end():].strip()]) if m else ('', [line])
        else:
            body.append(line)
    if body:
        yield label, '\n'.join(body)


def build():
    stard, _, _matrix = joblib.load(INDEX)
    del _matrix
    records = [json.loads(s) for s in (SNAPSHOT/'manifest.jsonl').read_text().splitlines()]
    records = [r for r in records if r['source']=='npc' and 'file' in r]
    for r in json.loads((SNAPSHOT/'supplement/sources.json').read_text()):
        rel = Path('supplement')/r['title']
        records.append(dict(r, source='官方补充', id=r['sha256'][:16], published='2023-12-29',
                            title=r['title'], text=str(rel)+'.txt', file=str(rel)+('.pdf' if '2023' in r['title'] else '.html')))
    docs, by_key = [], {}
    for r in records:
        assert hashlib.sha256((SNAPSHOT/r['file']).read_bytes()).hexdigest()==r['sha256']
        for seq, (article, content) in enumerate(sections((SNAPSHOT/r['text']).read_text())):
            if not content.strip():
                continue
            for offset in range(0,len(content),540):
                chunk = content[offset:offset+600]
                name = r['title']+article
                docs.append(dict(id=f"{r['source']}:{r['id']}:{seq}:{offset}", name=name, content=chunk,
                                 article=article, title=r['title'], source=r['source'], published=r['published'], effective=r.get('effective'),
                                 url=r['url']))
                if article:
                    by_key[key(name)] = True
    counts = Counter(d['source'] for d in docs)
    for d in stard:
        if key(d['name']) not in by_key:
            docs.append(dict(d, source='STARD'))
    enc = TfidfVectorizer(analyzer='char',ngram_range=(1,2),min_df=2,sublinear_tf=True,dtype=np.float32)
    matrix = enc.fit_transform(d['name']+' '+d['content'] for d in docs)
    tmp = MIXED.with_suffix('.tmp')
    joblib.dump((docs,enc,matrix.T.tocsr()),tmp)
    tmp.replace(MIXED)
    print('official documents',len(records),'chunks',counts,'total chunks',len(docs))


class MixedSearch:
    def __init__(self):
        self.docs,self.encoder,self.postings = joblib.load(MIXED)

    def search(self, question, k=3):
        q = re.sub(r'(?<=第)[0-9]+(?=条)|(?<=之)[0-9]+',arabic,question)
        scores = (self.encoder.transform([q]) @ self.postings).toarray()[0]
        normalized = key(q)
        cited = set(CITATION.findall(q))
        ranked = []
        direct = []
        for idx in np.flatnonzero(scores):
            d = self.docs[idx]
            value = float(scores[idx])
            if d['source'] != 'STARD':
                name = key(d['title'])
                value *= 1.12
                if name in normalized and cited and d['article'] in cited:
                    direct.append(idx)
                    value += 2
                if d['title'] == '中华人民共和国刑法' and '2020' not in q:
                    value *= 0.82
                if d.get('effective') and d['effective'] > SNAPSHOT.name:
                    value *= 0.85
            ranked.append((value,idx))
        if direct:
            matches = set(direct)
            ranked = [item for item in ranked if item[1] in matches]
        found,seen = [],set()
        for _,idx in sorted(ranked,reverse=True):
            d = self.docs[idx]
            ident = key(d['name']) if d.get('article') or d['source']=='STARD' else d['id']
            if ident not in seen:
                found.append(d)
                seen.add(ident)
                if len(found)==k:
                    break
        return found


if __name__=='__main__':
    build()
