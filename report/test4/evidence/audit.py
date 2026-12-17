"""Run with test1/.venv/bin/python -B report/test4/evidence/audit.py after rebuilding v2."""
from pathlib import Path as P
import csv,json,hashlib,sys,os,shutil,collections,datetime,math
out=P(__file__).resolve().parent
os.chdir(out)
R=out.parents[2]
V=R/'legal_b11_v2'
W=R/'legal_b11_budget_v3'
sys.path.insert(0,str(W/'src'))
from metrics import measures
from analysis import bootstrap,design,proxy
import numpy as np
def read(p):return json.loads(P(p).read_text())
def lines(p):return [json.loads(t) for t in P(p).read_text().splitlines()]
def csvrows(p):return list(csv.DictReader(P(p).open(encoding='utf-8-sig')))
def dump(p,rows):
    with P(p).open('w',encoding='utf-8-sig',newline='') as f:
        c=csv.DictWriter(f,list(rows[0]));c.writeheader();c.writerows(rows)
def sha(p):return hashlib.sha256(p.read_bytes()).hexdigest()
def check(d,k,v):assert math.isclose(float(d[k]),float(v),abs_tol=1e-7),(d,k,v)
P('v3').mkdir(exist_ok=True)
for f in (R/'report/test3_b11_budget/tables').glob('*.csv'):shutil.copyfile(f,'v3/'+f.name)
jobs=[];names={'test1':'27B','test2':'0.8B','test3':'4B'}
def add(batch,method,scale,kind,seconds,source,job='',status='DONE',gpu='',start='',end='',tier='process'):
    jobs.append(dict(batch=batch,scale=scale,task=method,category=kind,scope=tier,seconds=float(seconds),gpu_h=float(seconds)/3600,status=status,id=job,gpu=gpu,start=start,end=end,source=str(source.relative_to(R))))
p=R/'reports/formal_ledger.jsonl'
for i,r in enumerate(lines(p)):
    scale,kind,stage=r['job'];assert r['returncode']==0
    add('早期',kind+' '+(stage or ''),names[scale],'训练' if 'train' in kind else '评测',r['seconds'],p,str(i+1))
for batch,folder in [('全文V1',R/'cpt_fulltext_v1'),('V2',V)]:
    p=folder/'benchmark/speed.json';r=read(p)
    add(batch,'吞吐测速',r['model'].split('-')[-1],'演练',r['process_seconds'],p)
for root,batch in [(V,'V2'),(W,'V3')]:
    p=root/'logs/jobs.jsonl';starts={};done=set()
    vjobs={r['job']:r for r in csvrows('v3/gpu_jobs.csv')}
    for r in lines(p):
        if 'job' not in r:continue
        j=r['job']
        if r['status']=='RUNNING':
            assert j not in starts
            starts[j]=r;continue
        assert j not in done;done.add(j)
        a=starts[j];cmd=a['cmd']
        def opt(k):return cmd[cmd.index(k)+1] if k in cmd else ''
        if batch=='V2':
            script=P(cmd[2]).stem;sec=r['wall_seconds'];scale=names.get(opt('--scale'),'共用')
            task=' '.join([script,opt('--stage'),opt('--split'),opt('--recipe'),opt('--seed'),opt('--corpus')]).strip()
            if '--smoke' in cmd:kind='演练'
            elif script in ['train_lm','align','align_microbatch','full_branch']:kind='训练'
            elif script=='generate':kind='自由生成'
            elif script in ['dense','retrieval_eval']:kind='编码和检索'
            elif script=='fixed_generate':kind='固定候选'
            else:kind='PPL和验证'
        else:
            z=vjobs[j];sec=r['wall_s'];check(z,'wall_s',sec)
            task=z['stage'];scale=z['scale'];kind='演练' if z['mode']=='smoke' else ('训练' if task in ('M','P','D','C','E','Mix','X5','X74') else '评测')
            task+=' / '+z['seed']
        assert a['gpu']==r['gpu']
        assert abs((datetime.datetime.fromisoformat(r['utc'])-datetime.datetime.fromisoformat(a['utc'])).total_seconds()-sec)<1
        add(batch,task,scale,kind,sec,p,j,r['status'],a['gpu'],a['utc'],r['utc'])
    assert done==set(starts)
    if batch=='V3':assert done==set(vjobs)
def part(batch,task,scale,kind,sec,p):
    add(batch,task,scale,kind,sec,p,tier='segment')
for scale in names:
    for p in sorted((R/scale/'checkpoints').glob('*/complete.json')):
        task=p.parent.name
        if task.startswith('smoke') or scale=='test1':
            part('早期',task,names[scale],'演练' if task.startswith('smoke') else '训练',read(p)['seconds'],p)
for split in ('val','test'):
    for p in sorted((R/'test1/results').glob(split+'_*.jsonl')):
        part('早期',p.stem,'27B','评测',sum(r['generate_seconds']+r['retrieval_seconds'] for r in lines(p)),p)
b=R/'test1/results/b11';p=b/'training.json';t=read(p)
part('早期','B11 load','27B','训练',t['load_seconds'],p)
for k,r in t['stages'].items():part('早期','B11 '+k,'27B','训练',r['seconds']+r['save_seconds'],p)
p=b/'selection.json'
for k,r in read(p)['validation'].items():part('早期','B11 val '+k,'27B','评测',r['eval_seconds'],p)
p=b/'comparison.csv'
for r in csvrows(p):part('早期','B11 test '+r['method'],'27B','评测',r['eval_seconds'],p)
v2=[];curves=[]
for r in csvrows('v2/runs.csv'):
    path=V/r['run_dir'];events=lines(path/'events.jsonl')
    cost=next(x for x in csvrows('v2/training_cost.csv') if x['run']==path.name)
    updates=sum(e.get('seconds',0) for e in events)
    check(cost,'update_hours',updates/3600)
    if not cost['gpu_hours']:part('V2','SFT seed 7','0.8B','训练',updates,path/'events.jsonl')
    for e in events:
        if 'dev_nll' in e:curves.append(dict(scale=names[r['scale']],stage=r['stage'],recipe=r['recipe'],seed=r['seed'],step=e['step'],dev_nll=e['dev_nll']))
    if r['stage']=='cpt_full':
        assert read(path/'parent.json')['parent']==sha(V/'manifests/test2.weights.json')
        r['parent']='test2/models/Qwen3.5-0.8B'
    v2.append(dict(**r,update_h=updates/3600,job_h=cost['gpu_hours'],peak_GiB=cost['peak_gib']))
dump('v2/complete_training.csv',v2);dump('v2/loss.csv',curves)
dump('jobs.csv',jobs)
group=collections.defaultdict(list)
for j in jobs:group[j['batch'],j['category'],j['scope']].append(j)
agg=[dict(batch=k[0],category=k[1],scope=k[2],n=len(g),hours=sum(r['gpu_h'] for r in g),failed_h=sum(r['gpu_h'] for r in g if r['status']=='FAILED')) for k,g in group.items()]
dump('cost.csv',agg)
for r in agg:print(*r.values())
for key in ('process','segment','all','训练'):
    print(key,sum(j['gpu_h'] for j in jobs if key in ('all',j['category'],j['scope'])))
intervals=collections.defaultdict(list)
for j in jobs:
    if j['start']:intervals[j['gpu']].append((j['start'],j['end']))
for k,g in intervals.items():
    g.sort()
    print(k[:12],len(g),'overlaps',sum(a[1]>b[0] for a,b in zip(g,g[1:])))
st=csvrows('v3/stages.csv')
for r in st:
    f=W/'formal'/r['scale']/r['seed']/r['stage']/'complete.json';d=read(f)
    check(r,'effective_s',d['used']);check(r,'steps',d['step']);assert d['sha256']==r['model_hash']
for s,field in [(v2,'update_h'),(v2,'job_h'),(st,'effective_s'),(st,'wall_s')]:
    print(field,len(s),sum(float(r[field] or 0) for r in s)/(3600 if field.endswith('_s') else 1))
for stage in ['cpt','cpt_full','sft','cpt_sft','disc_sft','dpo','grpo','dpo_grpo','sft_grpo']:
    z=[r for r in v2 if r['stage']==stage];print(stage,len(z),sum(r['update_h'] for r in z))
print('V2 non smoke GPU wall',sum(r['gpu_h'] for r in jobs if r['batch']=='V2' and r['category']=='训练' and r['status']=='DONE' and r['scope']=='process'))
print('V2 test generation',sum(j['gpu_h'] for j in jobs if j['task'].startswith('generate ') and 'test' in j['task']))
gold={r['id']:r for r in lines(V/'splits/test_gold.jsonl')}
core=lines(W/'data/core.jsonl');records=[];scores={}
for path in sorted((W/'formal').glob('*/*/test-*/predictions.jsonl')):
    scale,seed,method=path.parts[-4:-1];m=method[5:]
    data=lines(path)
    assert sha(path)==read(path.parent/'complete.json')['sha256']
    assert [r['id'] for r in data]==[r['id'] for r in core]
    count=collections.Counter();hits=[]
    for r in data:
        v=measures(r,gold[r['id']]);text=r['prediction'].strip()
        if r['source']=='stard':
            hit=int(v['strict_hit1'][0]);count['stard_count']+=hit;hits.append(hit)
        elif r['source']=='CMMLU':
            count['cmmlu_count']+=int(v['accuracy'][0]);count['format_error_count']+=int(text not in list('ABCD'))
        else:
            count['refusal_count']+=int(v['correct_refusal'][0]);count['date_flag_count']+=proxy(text)['date_flag']
    row=next(r for r in csvrows('v3/by_seed.csv')+[dict(r,seed='7') for r in csvrows('v3/extension_results.csv')] if (r['scale'],r['seed'],r['method'])==(scale,seed,m))
    for k,v in count.items():check(row,k,v)
    if seed=='7':scores[scale,m]=np.array(hits)
    records.append(dict(scale=scale,seed=seed,method=m,n=len(data),**count,sha256=sha(path)))
assert len(records)==30
dump('v3/verified.csv',records)
for r in csvrows('v3/paired.csv'):
    if r['primary']!='True':continue
    a,b=r['contrast'].split('-');delta=scores[r['scale'],a]-scores[r['scale'],b]
    check(r,'pp',100*delta.mean())
    draws=bootstrap([delta],design(core,gold,'stard'))
    for k,v in zip(('lo95','hi95','bonferroni_lo','bonferroni_hi'),np.quantile(draws,[.025,.975,.025/6,1-.025/6])):check(r,k,v)
print('Verified',len(records)*486,'core and extension predictions, 6 primary intervals')

# Half-open device intervals. Use UTC for unions and monotonic clocks for job totals.
unions=[]
for gpu,spans in intervals.items():
    merged=[]
    for a,b in sorted(spans):
        if merged and a<=merged[-1][1]:merged[-1][1]=max(merged[-1][1],b)
        else:merged.append([a,b])
    for a,b in merged:
        sec=(datetime.datetime.fromisoformat(b)-datetime.datetime.fromisoformat(a)).total_seconds()
        unions.append(dict(gpu=gpu,start=a,end=b,seconds=sec,hours=sec/3600))
dump('devices.csv',unions)
for gpu in list(intervals)+['all']:
    print('device',gpu[:10],sum(r['gpu_h'] for r in jobs if r['start'] and gpu in (r['gpu'],'all')),sum(r['hours'] for r in unions if gpu in (r['gpu'],'all')))
for scale in ['0.8B','4B','27B']:
    print(scale,[sum(float(r['update_h']) for r in v2 if names[r['scale']]==scale),sum(float(r['effective_s']) for r in st if r['scale']==scale)/3600])
    print('early training',sum(r['gpu_h'] for r in jobs if r['scale']==scale and r['batch']=='早期' and r['category']=='训练'))
    for code in 'ABC':
        p=W/'formal'/scale/'7'/('test-'+code)/'predictions.jsonl'
        print(code,lines(p)[0]['prediction'][:66])
print(gold['stard-283']['gold'])
for path in sorted((W/'formal').glob('*/7/law-*/predictions.jsonl')):
    scale,_,method=path.parts[-4:-1];d=lines(path)
    assert len(d)==len(set(r['id'] for r in d))==300
    for row in csvrows('v3/lawbench.csv'):
        if row['scale']==scale and row['method']==method[4:]:
            correct=sum(measures(r,gold[r['id']])['official_accuracy'][0] for r in d if row['task'] in ('all',r['task']))
            check(row,'correct',correct)
print('lawbench complete')
for paths in ('v3/verified.csv','v3/stages.csv','v2/runs.csv','v2/scores.csv','v2/evaluation.csv','jobs.csv','devices.csv'):
    print(paths,len(csvrows(paths)))

