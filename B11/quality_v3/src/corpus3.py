from common import *
from eval_citation import citation,refs
from functools import lru_cache
import re,sqlite3,unicodedata
root=W.parent
Q=root/'quality_v2'
def norm(text):return re.sub(r'\W','',unicodedata.normalize('NFKC',text)).lower()
def squash(text):return re.sub(r'\s','',text)
def key(name):return citation(cite(name))
def valid(text):
 return redact(text)==text and not re.search(r'@|<\||[0-9]{10,}|[�]|https?://|微信号|身份证号',text)
@lru_cache
def docs():
 db=sqlite3.connect((root/'rag_v4/data/clean.sqlite').as_uri()+'?mode=ro&immutable=1',uri=True)
 a=list(db.execute('select id,name,body from texts where id>562522 order by id'))
 assert sha(js(a))==read(root/'quality_v1/indexes/qwen4/config.json')['corpus']
 return [dict(chunk_id=str(i),name=n,body=b) for i,n,b in a]
@lru_cache
def laws():
 result={}
 for d in rows(Q/'data/cpt.jsonl'):
  k=citation('《'+d['title']+'》'+d['article'])
  assert k and k not in result and d['text'].strip().startswith(d['article'])
  result[k]=d
 assert len(result)==40916
 return result
def matches(d):
 k=key(d['name'])
 if k not in laws():return False
 a=laws()[k]
 return squash(a['text'].lstrip()[len(a['article']):])==squash(d['body'])
def targets(r):return {key(x) for x in r['gold']}-{None}
def val():return list(rows('data/val.jsonl'))
