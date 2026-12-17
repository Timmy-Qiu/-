from common import *
import secrets,random,io,itertools
from tables import export
from analysis import proxy
Q=W/'review'
labels=['insufficient','fabricated','irrelevant','deadline_only']
fields=['code','question','answer',*labels,'notes']
def csvstr(rr):
    stream=io.StringIO();w=csv.DictWriter(stream,fields);w.writeheader();w.writerows(rr);return '\ufeff'+stream.getvalue()
def create(panels):
    salt=Q/'salt'
    if not salt.exists():save(salt,secrets.token_hex(32))
    key=salt.read_text()
    questions={r['id']:r['question'] for r in rows(D/'core.jsonl') if r['source']=='unanswerable'}
    unique={};link=[];pre=[]
    for (s,seed,a),rr in panels.items():
        for r in rr:
            if r['source']!='unanswerable':continue
            q=questions[r['id']];text=r['prediction']
            code=sha(js([key,q,text]))[:18]
            unique[code]=dict(code=code,question=q,answer=text)
            link.append(dict(code=code,scale=s,seed=seed,method=a,id=r['id']))
            pre.append(dict(code=code,source='regex-v1',**proxy(text)))
    if not link:return
    bundle=Q/sha(js(link))[:12];bundle.mkdir(exist_ok=True)
    lines(bundle/'private_map.jsonl',link)
    lines(bundle/'private_proxy.jsonl',pre)
    for annotator in 'AB':
        data=list(unique.values());random.Random(key+annotator).shuffle(data)
        out=bundle/f'blank_{annotator}.csv'
        if not out.exists():save(out,csvstr(data))
    save(Q/'latest.json',dict(folder=bundle.name,unique=len(unique),total=len(link),status='PENDING'))
def resolve(bundle):
    main={r['code']:r for r in csv.DictReader((bundle/'blank_A.csv').open(encoding='utf-8-sig'))}
    def read_labels(name,keys):
        with (bundle/name).open(encoding='utf-8-sig') as f:raw=list(csv.DictReader(f))
        assert len(raw)==len(keys) and {r['code'] for r in raw}==set(keys)
        result={}
        for r in raw:
            c=r['code'];assert all(r[k]==main[c][k] for k in ['question','answer'])
            assert all(r[k] in ['0','1'] for k in labels)
            result[c]=tuple(int(r[k]) for k in labels)
        return result
    a,b=[read_labels(n+'.csv',main) for n in 'AB']
    disagreements={k for k in main if a[k]!=b[k]}
    audit=dict(items=len(main),disagreements=len(disagreements),agreement={key:sum(a[c][i]==b[c][i] for c in main)/len(main) for i,key in enumerate(labels)})
    save(bundle/'agreement.json',audit)
    if disagreements:
        save(bundle/'blank_arbitration.csv',csvstr([main[k] for k in sorted(disagreements)]))
        if not (bundle/'arbitration.csv').exists():return print('PENDING arbitration',len(disagreements))
        a.update(read_labels('arbitration.csv',disagreements))
    final=collections.defaultdict(list)
    for r in rows(bundle/'private_map.jsonl'):final[r['scale'],r['seed'],r['method']].append(a[r['code']])
    export('human_'+bundle.name,[dict(scale=s,seed=seed,method=m,n=len(v),**{key:sum(x[i] for x in v) for i,key in enumerate(labels)}) for (s,seed,m),v in final.items()])
    save(bundle/'resolved.json',dict(**audit,status='DONE',files={f.name:digest(f) for f in bundle.glob('*.csv')}))
if __name__=='__main__':resolve(Q/read(Q/'latest.json')['folder'])
