from collections import Counter,defaultdict
import json,re,zipfile
from pathlib import Path
from laws import W,sha,norm
from cail import redact
ARTICLE=r'第[0-9〇零一二三四五六七八九十百千万两]+条(?:之[0-9〇零一二三四五六七八九十百千万两]+)?'
def make(source,sid,text,answer,version,**extra):
    text=redact(text.strip());answer=redact(answer.strip())
    return dict(id=source+'-'+sha(str(sid)),source_id=str(sid),source=source,text=text,answer=answer,sha256=sha(text),version=version,parent_ids=[],group_id=source+'-'+sha(norm(text)),**extra)
def cases():
    root=W/'raw/cases';items=[i for i in json.loads((root/'DATA-MANIFEST.json').read_text())['files'] if i['corpus']=='cases'];assert len(items)==5580
    for item in items:
        p=root/item['path'];body=p.read_bytes()
        import hashlib
        assert hashlib.sha256(body).hexdigest()==item['sha256']
        s=body.decode();parts=re.split(r'(?m)^##\s+([^\n]+)\n',s)
        sec={k.strip():v.strip() for k,v in zip(parts[1::2],parts[2::2])}
        fact=sec.get('基本案情','')
        fact=re.split(r'(?:人民法院|法院|本院)(?:经审理认为|经审理判决|判决如下|判决：|判决:)|(?:一审|二审)法院判决',fact)[0].strip()
        if len(fact)<30:continue
        holding=next((v for k,v in sec.items() if '要旨' in k or '要点' in k),'')
        reason=next((v for k,v in sec.items() if k.endswith('理由')),'')
        ref='\n'.join(v for k,v in sec.items() if '法条' in k or '索引' in k)
        articles=sorted({'《'+m.group(1)+'》'+m.group(2) for m in re.finditer(r'《([^》\n]{2,80})》\s*('+ARTICLE+r')',ref)})
        answer='\n'.join(k+'：'+v for k,v in [('裁判要旨',holding),('裁判理由',reason),('关联法条','、'.join(articles))] if v)
        if not answer:continue
        # Source headers can contain court and litigant details. Only retain hashed grouping keys.
        meta=dict(re.findall(r'(?m)^([a-z_]+):\s*([^\n]+)',parts[0]))
        ids=[sha(v.strip()) for k,v in meta.items() if k in ('case_no','case_id') and v.strip() not in ('null','""','-')]
        yield make('cases',item['stable_id'],fact,answer,'e625d80181a8fa006e8c474aa57ef1e24a572dc4',case_keys=ids,category=meta.get('case_category','未标明'),holding=redact(holding),gold=articles,usage='local-research-only')
def sources():
    root=W.parent/'test1/data'
    for p in sorted((root/'disc_law_sft').glob('*.jsonl')):
        variant='pair' if 'Pair' in p.name else 'triplet'
        for line in p.open():
            d=json.loads(line)
            if not str(d['id']).startswith('legal_question_answering_'):continue
            q=d['input'];a=d['output'];ref=(d.get('reference') or '')
            if not isinstance(ref,str):ref=json.dumps(ref,ensure_ascii=False)
            if not q.strip() or not a.strip():continue
            yield make('disc',variant+'/'+d['id'],q,a,'fb12cf02809a85724f7e36977529b1d4b5f9f920',variant=variant,gold_reference=redact(ref))
    for p in sorted((W/'raw/fuzi').glob('*/*.jsonl')):
        # No paired candidate labels established for retrieval export.
        if p.parent.name not in ('hanfei','lawGPT_zh'):continue
        for i,line in enumerate(p.open()):
            d=json.loads(line);q=d.get('input','') or '';a=d.get('output','') or ''
            if not q.strip() or not a.strip() or not re.search('法|刑|诉|罪|合同|赔偿|纠纷|劳动|婚姻|侵权|债|法院|律师|判决',q+a):continue
            yield make('fuzi',f'{p.stem}/{i}',q,a,'3dd37a51cefd84a9ce4bef89282e36ba6161d9fe',instruction=d.get('instruction',''))
    with zipfile.ZipFile(W/'raw/summary/cail2020_sfzy_big.zip') as z:
        assert z.namelist()==['train.json'] and z.getinfo('train.json').file_size<1024**3
        for line in z.open('train.json'):
            d=json.loads(line);txt='\n'.join(v['sentence'] for v in d['text']);a=d['summary']
            if txt.strip() and a.strip():yield make('summary',d['id'],txt,a,'zenodo-11057826-v1')
def main():
    import argparse
    p=argparse.ArgumentParser();p.add_argument('scope',choices=['cases','other']);args=p.parse_args()
    target=W/f'processed/{args.scope}_unsplit.jsonl';temp=target.with_suffix('.part');counts=Counter()
    with temp.open('w') as f:
        for r in cases() if args.scope=='cases' else sources():
            f.write(json.dumps(r,ensure_ascii=False)+'\n');counts[r['source']]+=1
    temp.replace(target);print(json.dumps(counts))
if __name__=='__main__':main()
