from common import *
import sqlite3,unicodedata,itertools
from eval_citation import citation
def texts():
    from zipfile import ZipFile
    import io,csv
    sources=collections.defaultdict(list)
    for line in (V/'processed/laws_dev.jsonl').open():
        r=json.loads(line);sources['法规'].append((r['id'],r['text']))
    for line in (V/'splits/source_groups.jsonl').open():
        r=json.loads(line)
        if r['source']=='cases' and r['split']=='dev':sources['裁判理由'].append((r['id'],r['answer']))
    with ZipFile(V/'raw/cmmlu/cmmlu.zip') as z:
        for p in z.namelist():
            if p.startswith('dev/') and p.endswith('.csv') and 'law' not in p and 'jurisprudence' not in p:
                for j,r in enumerate(csv.DictReader(io.StringIO(z.read(p).decode('utf-8-sig')))):
                    sources['通用试题文本'].append((f'{p}-{j}',r['Question']+'\n'+'\n'.join(r[c] for c in 'ABCD')))
    return {s:sorted(v,key=lambda r:sha('7/ppl/'+r[0]))[:48] for s,v in sources.items()}
def norm(s):return re.sub(r'[\W_]+','',unicodedata.normalize('NFKC',s))
def history():
    runs=list(csv.DictReader((W.parent/'report/test2/data/runs.csv').open(encoding='utf-8-sig')))
    costs={r['run']:r for r in csv.DictReader((V/'results/training_cost.csv').open())}
    receipts=[]
    for r in runs:
        p=V/r['run_dir'];a=read(p/'parent.json');c=read(p/'complete.json')
        assert c['steps']==int(r['steps']) and c.get('best',c['last'])==r['selected']
        assert digest(p/r['selected']/H)==r['adapter_sha256']==c.get('best_sha256',c.get('sha256'))
        assert a['seed']==int(r['seed']) and a['scale']==r['scale']
        h=a.get('parent_hash',a['parent']);base=V/f"manifests/{a['scale']}.weights.json"
        if h!=digest(base):assert h==digest(Path(a.get('parent_path',a['parent']))/H)
        ev=list(rows(p/'events.jsonl'))
        assert max(e.get('step',0) for e in ev)==c['steps']
        receipts.append(dict(path=r['run_dir'],selected=r['adapter_sha256'],last=digest(p/c['last']/H),events=digest(p/'events.jsonl'),parent=h,cost=costs.get(p.name)))
    assert len(receipts)==27
    save(D/'history.json',receipts)
    print('history',len(receipts))
def audit():
    lock=read(V/'configs/final_lock.json')
    assert digest(V/'configs/matrix.yaml')==lock['matrix_hash'] and digest(V/'manifests/freeze.json')==lock['freeze_hash']
    assert digest(W/'configs/legal_aliases.json')==lock['alias_hash']
    for n,h in lock['code'].items():assert digest(V/'src'/n)==h,n
    for n,h in {**read(V/'manifests/freeze.json')['files'],**read(V/'manifests/preference_freeze.json')['files'],'locked_test_inputs.jsonl':lock['input_hash']}.items():assert digest(S/n)==h,n
    assert digest(S/'test_gold.jsonl')==lock['gold_hash']
    print('lock files verified')
    test=list(rows(S/'locked_test_inputs.jsonl'))
    core=[r for r in test if r['source'] in ('stard','CMMLU','unanswerable')]
    assert collections.Counter(r['source'] for r in core)==dict(stard=150,CMMLU=300,unanswerable=36)
    assert len({r['id'] for r in core})==486
    assert all(set(r)=={'id','question','group_id','task','source'} for r in test)
    lines(D/'core.jsonl',core)
    lines(D/'cail.jsonl',[r for r in test if r['source']=='cail'])
    dev=[r for r in rows(S/'stard_development.jsonl') if r['split']=='dev']
    assert len(dev)==64
    lines(D/'dev.jsonl',[{k:r[k] for k in core[0]} for r in dev])
    assert all(any(citation(cite(x)) for x in r['gold']) for r in dev)
    groups={}
    for n in ['train_sft','train_grpo','dpo2k_with_cases','train_cpt','rag_cases','test_inputs','dev']:
        groups[n]={r['group_id'] for r in rows(S/f'{n}.jsonl')}
    groups['dev'].update(r['group_id'] for r in dev)
    groups['all_dev']=set()
    train=set();hold=set();held_text={norm(r['question']) for r in core+dev}
    hits=collections.Counter()
    for r in rows(S/'source_groups.jsonl'):
        (train if r['split']=='train' else hold).add(r['group_id'])
        if r['split']=='dev':groups['all_dev'].add(r['group_id'])
        if r['split']=='train' and norm(r['text']) in held_text:hits[r['source']]+=1
    assert not train&hold and not hits,hits
    groups['dev']|=groups.pop('all_dev')
    overlaps={a+'|'+b:len(groups[a]&groups[b]) for a,b in itertools.combinations(groups,2) if 'rag_cases' not in (a,b) or {a,b}&{'test_inputs','dev'}}
    assert not any(overlaps.values()),overlaps
    lg=[{r['group_id'] for r in rows(V/f'processed/laws_{k}.jsonl')} for k in ['train','dev','test']]
    assert all(not a&b for a,b in itertools.combinations(lg,2))
    print('groups',overlaps)
    save(D/'ppl.json',texts())
    cfg=V/'results/retriever_selection.json';sel=read(cfg)
    assert digest(cfg)==lock['retriever_selection_hash'] and sel['method']=='dense' and sel['k']==3
    versions=[digest(V/q) for q in ['manifests/bm25_archive.json','manifests/dense_laws.json','src/retrieval_eval.py','src/dense.py']]
    assert versions==sel['evidence_versions']['laws']
    root=Path(sel['cache']['laws']);assert root==V/'cache/ranked'/sha('|'.join(versions))[:16]
    index=read(V/'manifests/dense_laws.json');db=V/'indexes/laws_all_bm25.sqlite'
    assert digest(db)==index['sqlite_hash'] and digest(index['path'])==index['sha256']
    sig=hashlib.sha256();keep={r['id'] for r in core};needed=set();rag={}
    for r in test:
        key=sha(r['question']);raw=(root/(key+'.json')).read_bytes()
        sig.update(key.encode()+hashlib.sha256(raw).digest())
        if r['id'] not in keep:continue
        rec=json.loads(raw);hits=rec['hits']['dense'][:3]
        assert len(hits)==3 and all(set(h)=={'chunk_id','name','body'} for h in hits)
        needed.update((h['chunk_id'],h['name'],h['body']) for h in hits)
        rag[r['id']]=dict(query=key,hits=hits,legacy_search_s=rec['seconds']['dense'])
    assert sig.hexdigest()==read(V/'manifests/cache_audit_laws.json')['cache_digest']
    with sqlite3.connect(f'file:{db}?mode=ro&immutable=1',uri=True) as con:
        for tup in con.execute('SELECT chunk_id,name,body FROM docs'):needed.discard(tup)
    assert not needed
    save(D/'rag.json',rag)
    meta=dict(v2_lock=digest(V/'configs/final_lock.json'),gold=lock['gold_hash'],files={n:digest(D/n) for n in ['rag.json','ppl.json','dev.jsonl','core.jsonl','cail.jsonl']},index=index,cache=sig.hexdigest(),groups={k:len(v) for k,v in groups.items()},law_groups=list(map(len,lg)),intersections=overlaps,exact_train_core_text_matches=0,history=read(V/'manifests/benchmarks.json'))
    save(D/'audit.json',meta);print('audit complete')
if __name__=='__main__':history();audit()
