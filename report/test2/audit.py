"""Read-only audit. Run with /projects/qty/test1/.venv/bin/python -B audit.py NEW_DIRECTORY."""
import os,sys,hashlib,csv,json,ast,datetime,shutil
from collections import Counter,defaultdict
from pathlib import Path as P
out=P(sys.argv[1]).resolve()
out.mkdir(exist_ok=False,parents=True)
root=P(__file__).resolve().parents[2]
w=root/'legal_b11_v2'
os.environ.update(W=str(w),HF_HUB_OFFLINE='1',CUDA_VISIBLE_DEVICES='',TOKENIZERS_PARALLELISM='false',OMP_NUM_THREADS='1')
os.chdir(w)
sys.path.insert(0,str(w/'src'))
sys.dont_write_bytecode=True
def read(p):
    return json.loads(P(p).read_text())
def lines(p):
    with open(p) as f:
        for line in f:yield json.loads(line)
def table(name,rows):
    with (out/(name+'.csv')).open('w',encoding='utf-8-sig') as f:
        writer=csv.DictWriter(f,list(rows[0]));writer.writeheader();writer.writerows(rows)
def sha(p):
    with open(p,'rb') as f:return hashlib.file_digest(f,'sha256').hexdigest()
def check(p,expected):
    actual=sha(p)
    assert actual==expected,(p,actual,expected)
    return actual
lock=read('configs/final_lock.json')
for n,k in [('splits/locked_test_inputs.jsonl','input'),('splits/test_gold.jsonl','gold'),('configs/matrix.yaml','matrix'),('manifests/freeze.json','freeze'),('results/retriever_selection.json','retriever_selection')]:
    check(n,lock[k+'_hash'])
for scale in ['test1','test2','test3']:check('manifests/'+scale+'.weights.json',lock['model_hashes'][scale+'/base'])
for n,v in lock['code'].items():check(P('src')/n,v)
paths=sorted(P('checkpoints').glob('*/*/*/parent.json'))+list(P('branches/cpt_full/checkpoints').glob('*/*/*/parent.json'))
runs=[];saved=set();missing=[]
for p in paths:
    d=p.parent;r=read(p);stage=r['stage'];scale=r['scale'];recipe=r.get('recipe','');events=list(lines(d/'events.jsonl'))
    assert not r['smoke']
    if not (d/'complete.json').exists():
        missing.append([str(d),events[-1]['step']]);continue
    c=read(d/'complete.json');best=c.get('best',c['last'])
    h=check(d/best/'adapter_model.safetensors',c.get('best_sha256') or c['sha256'])
    check(d/c['last']/'adapter_model.safetensors',c.get('last_sha256') or c['sha256'])
    parent=P(r.get('parent_path',r['parent']))
    if parent.name.startswith('step-'):check(parent/'adapter_model.safetensors',r.get('parent_hash',r['parent']))
    else:check('manifests/'+scale+'.weights.json',r['parent'])
    if 'freeze' in r:
        folder=P('branches/cpt_full') if recipe=='full' else P('.')
        name='cpt' if stage=='cpt' else recipe
        base=folder/'processed'/scale
        meta=base/(name+'_freeze.json')
        check(meta,r['freeze']);check(base/(name+'_train.'+('npy' if stage=='cpt' else 'jsonl')),read(meta)['train']['sha256'])
        check('src/train_lm.py',r['code'])
    else:
        check('splits/'+('dpo2k_with_cases.jsonl' if stage=='dpo' else 'train_grpo.jsonl'),r['data'])
        check('src/align_microbatch.py' if r.get('policy_microbatch') else 'src/align.py',r['code'])
    assert events[-1]['step']==c['steps']
    saved.add(h)
    label=next((k for k,v in lock['model_hashes'].items() if v==h),'')
    runs.append(dict(scale=scale,stage='cpt_full' if recipe=='full' else stage,recipe=recipe if stage!='cpt' else '',seed=r['seed'],steps=c['steps'],targets=c.get('targets',''),prompts=events[0].get('prompts',''),parameters=events[0]['parameters'],selected=best,selected_targets=next((e.get('tokens','') for e in events if e.get('step')==int(best[-6:])) ,''),dev_nll=c.get('best_nll',''),locked_as=label,run_dir=str(d),parent=str(parent.relative_to(root)),adapter_sha256=h))
assert all(k.endswith('/base') or v in saved for k,v in lock['model_hashes'].items())
table('runs',runs)
print('runs',len(runs),missing,flush=True)
for n in ('train_sft','train_grpo','train_cpt','dpo2k_with_cases'):
    k='preference_freeze' if n.startswith('dpo') else 'freeze'
    check('splits/'+n+'.jsonl',read('manifests/'+k+'.json')['files'][n+'.jsonl'])
full=read('processed/test2/full_cpt/freeze.json')
for p,h in full['source_hashes'].items():check(p,h)
check('processed/test2/full_cpt/tokens.u32',full['sha256'])
sft={r['id']:(r['source'],r['source_id'].split('/')[0] if r['source'] in ['disc','fuzi'] else '-') for r in lines('splits/train_sft.jsonl')}
assert len(sft)==20000
counts=Counter(sft.values());accepted=Counter();total=Counter();supervised=Counter()
for r in lines('processed/test2/mix20k_train.jsonl'):
    key=sft[r['id']];accepted[key]+=1;total[key]+=len(r['ids']);supervised[key]+=sum(t!=-100 for t in r['labels'])
assert sum(supervised.values())==2836953
table('sft_detail',[dict(source=k[0],subset=k[1],pool=v,accepted=accepted[k],excluded=v-accepted[k],sequence_tokens=total[k],targets=supervised[k]) for k,v in sorted(counts.items())])
print('sft',sum(total.values()),accepted,flush=True)
from transformers import AutoTokenizer
model=next((root/'test2/models').glob('Qwen*'))
tok=AutoTokenizer.from_pretrained(model,local_files_only=True)
for scale in ['test2','test3']:
    m=next((root/scale/'models').glob('Qwen*'))
    check(m/'tokenizer.json',sha(model/'tokenizer.json'))
tok4=AutoTokenizer.from_pretrained(m,local_files_only=True)
system=ast.literal_eval(next(n.value for n in ast.parse(P('src/prepare.py').read_text()).body if isinstance(n,ast.Assign) and n.targets[0].id=='SYS'))
pref=[]
for method,name in [('DPO','dpo2k_with_cases'),('GRPO','train_grpo')]:
    stats=defaultdict(Counter);ids=set()
    for r in lines('splits/'+name+'.jsonl'):
        prompt=tok.apply_chat_template([dict(role='system',content=system),dict(role='user',content=r['prompt'])],tokenize=False,add_generation_prompt=True,enable_thinking=False)
        assert prompt==tok4.apply_chat_template([dict(role='system',content=system),dict(role='user',content=r['prompt'])],tokenize=False,add_generation_prompt=True,enable_thinking=False)
        length=len(tok.encode(prompt,add_special_tokens=False))
        ans=[len(tok.encode(r[k],add_special_tokens=False))+1 for k in ['chosen','rejected']] if method=='DPO' else []
        c=stats[(r['source'],r.get('task',r.get('error_type')))];c['pool']+=1
        if length+max(ans,default=96)>2048:continue
        ids.add(r['id']);c['accepted']+=1;c['prompt_tokens']+=length;c['answers']+=sum(ans)
    assert len(ids)==(1978 if method=='DPO' else 988)
    if method=='DPO':
        for scale in ['test2','test3']:
            assert ids=={r['id'] for r in csv.DictReader(open('results/dpo_lengths_'+scale+'_train.csv'))}
    for (source,task),c in sorted(stats.items()):
        pref.append(dict(method=method,source=source,task=task,pool=c['pool'],accepted=c['accepted'],excluded=c['pool']-c['accepted'],prompt_tokens=c['prompt_tokens'],answer_tokens_both=c['answers'] if method=='DPO' else '',samples=c['accepted']*4 if method=='GRPO' else ''))
table('alignment',pref)
print(pref,flush=True)
from score import measures
from eval_citation import citation,refs
check('configs/legal_aliases.json',lock['alias_hash'])
fixed={r['id']:citation(r['gold']) for r in lines('splits/fixed_control_test/gold.jsonl')}
data={r['id']:r for r in lines('splits/locked_test_inputs.jsonl')}
gold={r['id']:r for r in lines('splits/test_gold.jsonl') if r['id'] in data}
assert data.keys()==gold.keys() and len(data)==2301
assert Counter(r['source'] for r in data.values())==lock['counts']
rows=[];metrics=[];fixed_scores=[]
for scale,stage,conds in lock['combinations']:
    for cond in ['fixed']+conds.split(','):
        is_fixed=cond=='fixed'
        base=P('results/fixed_control/test')/scale/stage if is_fixed else P('results/test')/scale/stage/cond
        question_ids=fixed.keys() if is_fixed else data.keys()
        done=list(base.glob('*/complete.json'))
        item=dict(scale=scale,stage=stage,condition=cond,status='pending',n=0,expected=len(question_ids),path='',sha256='')
        rows.append(item)
        if not done:
            partial=list(base.glob('*/predictions.jsonl'))
            if partial:
                buf=partial[0].read_bytes().split(b'\n')[:-1]
                ids=[json.loads(x)['id'] for x in buf]
                assert len(set(ids))==len(ids) and set(ids)<=question_ids
                item.update(status='partial',n=len(ids),path=str(partial[0]))
            continue
        assert len(done)==1
        record=read(done[0]);pred=done[0].parent/'predictions.jsonl'
        check(pred,record['sha256'])
        recs=list(lines(pred))
        assert {x['id'] for x in recs}==question_ids and len(recs)==len(question_ids)==record['n']
        assert all(x['model_hash']==lock['model_hashes'][scale+'/'+stage] for x in recs)
        item.update(status='complete',n=len(recs),path=str(pred),sha256=record['sha256'])
        if is_fixed:
            correct=sum(refs(x['prediction'])=={fixed[x['id']]} for x in recs)
            assert correct==record['correct']
            fixed_scores.append(dict(scale=scale,stage=stage,n=len(recs),correct=correct,accuracy=correct/len(recs)))
            continue
        scores=defaultdict(list)
        for x in recs:
            assert (x['scale'],x['stage'],x['condition'],x['source'])==(scale,stage,cond,data[x['id']]['source'])
            for k,v in measures(x,gold[x['id']]).items():
                scores[(x['task'] if x['source']=='LawBench' else x['source'],k)].append(v)
        for (source,k),vs in sorted(scores.items()):
            a,b=map(sum,zip(*vs))
            metrics.append(dict(scale=scale,stage=stage,condition=cond,task=source,metric=k,n=len(vs),num=a,den=b,value=a/b if b else ''))
table('evaluation',rows);table('scores',metrics);table('fixed_scores',fixed_scores)
def ident(r):return tuple(r[k] for k in ['scale','stage','condition','task','metric'])
original={ident(x):x for x in csv.DictReader(open('results/progress/interim_task_scores.csv'))}
for x in metrics:
    if ident(x) in original:
        y=original[ident(x)]
        assert all(abs(float(x[k])-float(y[k]))<1e-7 for k in ('num','den','n')),(x,y)
print('scores',len(metrics),len(original))
for f in ['training_cost','grpo_training_summary','dev_seed_nll_summary','full_dev_panel','extended_cpt_ppl','ppl_paired_dev','interim_endpoints','interim_pairs','progress/paired_secondary','progress/output_format','dpo_dev_progress','data_counts']:
    shutil.copyfile('results/'+f+'.csv',out/P(f+'.csv').name)
for f in ['reports/acceptance.json','configs/final_lock.json','STATUS.md','reports/eval_budget.md']:
    shutil.copyfile(f,out/(P(f).name+('.txt' if f.endswith('.md') else '')))
info=dict(utc=datetime.datetime.now(datetime.timezone.utc).isoformat(),completed_runs=len(runs),incomplete=missing,partial=[x for x in rows if x['status']=='partial'],fixed_groups=len(fixed_scores),free_groups=sum(x['status']=='complete' and x['condition']!='fixed' for x in rows),total_free_groups=len(rows)-len(lock['combinations']),free_metrics=len(metrics),metrics_cross_checked=len(set(original)&{ident(x) for x in metrics}))
(out/'snapshot.json').write_text(json.dumps(info,indent=2,ensure_ascii=False))
print(info)
