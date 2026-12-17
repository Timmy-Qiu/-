"""Compute named test endpoints and paired group-bootstrap deltas from locked predictions."""
import argparse,collections,csv,json,math,re
from pathlib import Path
import numpy as np
from pack import W,digest
from reward import CIT
from eval_citation import citation, refs
from prepare import cite
from unify import records
SUBJECTS='婚姻家庭 劳动纠纷 交通事故 债权债务 刑事辩护 合同纠纷 房产纠纷 侵权 公司法 医疗纠纷 拆迁安置 行政诉讼 建设工程 知识产权 综合咨询 人身损害 涉外法律 海事海商 消费权益 抵押担保'.split()
def common(a,b):
    a,b=set(a),set(b);return np.array([len(a&b),len(a),len(b)],dtype=float)
def rate(success,den=1):return [float(success),float(den)]
def rouge(a,b,n):
    p=collections.Counter(a[i:i+n] for i in range(len(a)-n+1));g=collections.Counter(b[i:i+n] for i in range(len(b)-n+1))
    shared=sum((p&g).values());return 2*shared/max(1,sum(p.values())+sum(g.values()))
def lcs(a,b):
    # Bit-parallel longest common subsequence over Unicode characters.
    masks=collections.defaultdict(int)
    for i,c in enumerate(b):masks[c]|=1<<i
    s=0
    for c in a:
        x=masks[c]|s;s=x & ~(x-((s<<1)|1))
    return s.bit_count()
def cail_labels(parsed, field):
    values=parsed.get(field)
    if not isinstance(values,list):
        return set()
    expected=int if field=='articles' else str
    return {v if type(v) is expected else ('invalid',json.dumps(v,ensure_ascii=False,sort_keys=True)) for v in values}


def measures(r,g):
    text=r['prediction'].strip();s=r['source'];out={};gold=g.get('gold')
    if s=='LawBench':
        opts=SUBJECTS if r['task']=='2-4' else list('ABCDE' if r['task']=='2-8' else 'ABCD')
        key=gold if r['task']=='2-4' else gold[6] if r['task']=='2-8' else gold[5]
        found={v for v in opts if v in text};assert key in opts
        out['official_accuracy']=rate(found=={key});out['official_abstention']=rate(not found)
    elif s=='CMMLU':out['accuracy']=rate(text==gold)
    elif s in ('cases','stard'):
        target={c for v in gold if (c:=citation(cite(v))) is not None}
        if target:
            pred=refs(text);t,p,total=common(pred,target)
            out['citation_micro_f1']=[2*t,p+total];out['citation_precision']=rate(t,p);out['citation_recall']=rate(t,total)
            out['no_citation']=rate(not pred);out['false_refusal']=rate(text=='资料不足')
            if s=='stard':out['strict_hit1']=rate(citation(text) in target)
    elif s=='cail':
        try:parsed=json.loads(text);valid=isinstance(parsed,dict)
        except ValueError:parsed={};valid=False
        if not valid:parsed={}
        out['parsed_json']=rate(valid)
        for k in ['articles','charges']:
            if not gold.get(k):continue
            p=cail_labels(parsed,k)
            out[k+'_missing_or_invalid']=rate(not p or any(isinstance(label,tuple) for label in p))
            t,npred,ng=common(p,gold[k]);out[k+'_micro_f1']=[2*t,npred+ng];out[k+'_set_em']=rate(p==set(gold[k]))
        if 'penalty' in gold:
            p=parsed.get('penalty') or {};p=p if isinstance(p,dict) else {};right=p.get('type')==gold['penalty']['type']
            out['penalty_accuracy']=rate(right)
            missing=not isinstance(p.get('type'),str) or not p['type'].strip()
            out['penalty_type_missing']=rate(missing)
            out['penalty_type_incorrect_given_output']=rate(not missing and not right,not missing)
            if gold['penalty']['type']=='有期徒刑':
                m=p.get('months');ok=right and type(m) in (float,int) and math.isfinite(m) and m>=0
                out['months_parse_coverage']=rate(ok);out['months_mae']=rate(abs(m-gold['penalty']['months']) if ok else 0,int(ok));out['wrong_penalty_type']=rate(not right and not missing);out['months_missing_or_invalid_given_type']=rate(right and not ok,right)
    elif s=='unanswerable':out['correct_refusal']=rate(text.strip('。')=='资料不足')
    if s in ('cases','summary') and g.get('answer'):
        a=re.sub(r'\s','',text);b=re.sub(r'\s','',g['answer'])
        out.update(char_rouge1=rate(rouge(a,b,1)),char_rouge2=rate(rouge(a,b,2)),char_rougeL=rate(2*lcs(a,b)/max(1,len(a)+len(b))))
    return out
def csvfile(path,rows):
    if not rows:return
    with path.open('w') as f:
        w=csv.DictWriter(f,fieldnames=list(rows[0]));w.writeheader();w.writerows(rows)
def grouped_bootstrap(a,b,groups,strata=None,seed=7):
    ids,inv=np.unique(groups,return_inverse=True);n=len(ids)
    sums=np.zeros((n,4));np.add.at(sums,inv,np.column_stack([a,b]));rng=np.random.default_rng(seed);draws=[]
    strata=strata if strata is not None else ['all']*len(groups)
    by_group={}
    for g,s in zip(groups,strata):
        if g in by_group:assert by_group[g]==s
        by_group[g]=s
    bins=collections.defaultdict(list)
    for i,g in enumerate(ids):bins[by_group[g]].append(i)
    for _ in range(100):
        sample=np.concatenate([rng.choice(v,(100,len(v)),replace=True) for v in bins.values()],axis=1);v=sums[sample].sum(1);mask=(v[:,1]>0)&(v[:,3]>0)
        draws.extend(v[mask,0]/v[mask,1]-v[mask,2]/v[mask,3])
    return list(np.quantile(draws,[.025,.975])) if draws else [None,None]
def main():
    lock=json.loads((W/'configs/final_lock.json').read_text());inputs=W/'splits/locked_test_inputs.jsonl';assert digest(inputs)==lock['input_hash']
    for name,expected in lock['code'].items():
        if digest(W/'src'/name)!=expected:raise ValueError(f'正式评分代码已变动 {name}')
    if digest(W/'configs/legal_aliases.json')!=lock['alias_hash']:raise ValueError('正式引用别名表已变动')
    goldfile=W/'splits/test_gold.jsonl';assert digest(goldfile)==lock['gold_hash']
    gold={r['id']:r for r in records(goldfile)};frozen_inputs={r['id']:r for r in records(inputs)};ids=set(frozen_inputs)
    case_category={r['id']:r.get('category','案例') for r in records(W/'splits/source_groups.jsonl') if r['source']=='cases' and r['id'] in ids}
    def stratum(k):
        r=frozen_inputs[k]
        if r['source']=='CMMLU':return r['task']
        if r['source']=='cases':return case_category.get(k,'案例')
        if r['source']=='stard':return str(min(3,len(gold[k]['gold'])))
        if r['source']=='cail':return gold[k]['gold'].get('penalty',{}).get('type','未知')
        return r['task']
    metrics=[];pairs=[];costs=[];by={};macros={}
    for scale,stage,conditions in lock['combinations']:
        for cond in conditions.split(','):
            root=W/'results/test'/scale/stage/cond
            ends=list(root.glob('*/complete.json'));assert len(ends)==1,(scale,stage,cond)
            fp=ends[0].parent/'predictions.jsonl';assert digest(fp)==json.loads(ends[0].read_text())['sha256']
            rows=list(records(fp));assert {r['id'] for r in rows}==ids
            pools=collections.defaultdict(dict);times=[]
            for r in rows:
                task=r['task'] if r['source']=='LawBench' else r['source']
                for metric,v in measures(r,gold[r['id']]).items():pools[task,metric][r['id']]=(r['group_id'],v)
                times.append([r['retrieval_seconds'],r['first_token_seconds'],r['generation_seconds']+r['retrieval_seconds'],r['output_tokens']/max(1e-8,r['generation_seconds'])])
            from macro import sufficient,macro,paired
            for field in ['articles','charges']:
                mdata={}
                for r in rows:
                    if r['source']!='cail' or not gold[r['id']]['gold'].get(field):continue
                    try:parsed=json.loads(r['prediction'])
                    except ValueError:parsed={}
                    pred=[str(k) for k in cail_labels(parsed,field)] if isinstance(parsed,dict) else []
                    g=[str(v) for v in gold[r['id']]['gold'][field]];mdata[r['id']]=(r['group_id'],g,pred)
                if not mdata:continue
                groups,g,p=zip(*mdata.values());labels=sorted({k for v in list(g)+list(p) for k in v});v=sufficient(g,p,labels).sum(0)
                metrics.append(dict(scale=scale,stage=stage,condition=cond,task='cail',metric=field+'_macro_f1',n=len(g),numerator='',denominator=len(labels),value=float(macro(v))))
                macros[scale,stage,cond,field]=mdata
            for (task,metric),data in pools.items():
                a=np.array([v for _,v in data.values()]);num,den=a.sum(0)
                metrics.append(dict(scale=scale,stage=stage,condition=cond,task=task,metric=metric,n=len(a),numerator=num,denominator=den,value=num/den if den else None))
                by[scale,stage,cond,task,metric]=data
            for i,label in enumerate(['retrieval_seconds','first_token_seconds','total_seconds','generation_tokens_per_second']):
                v=np.array(times)[:,i];costs.append(dict(scale=scale,stage=stage,condition=cond,metric=label,n=len(v),p50=np.median(v),p95=np.quantile(v,.95)))
    from variants import parent_labels
    for (scale,stage,cond,task,m),data in by.items():
        contrasts=[(parent_labels(stage),cond),(stage,{'laws':'closed','laws_cases':'laws'}.get(cond))]
        for baseline,bcond in contrasts:
            ref=by.get((scale,baseline,bcond,task,m))
            if ref is None:continue
            keys=sorted(data.keys()&ref.keys());aa=np.array([data[k][1] for k in keys]);bb=np.array([ref[k][1] for k in keys])
            if aa[:,1].sum()==0 or bb[:,1].sum()==0:continue
            lo,hi=grouped_bootstrap(aa,bb,[data[k][0] for k in keys],[stratum(k) for k in keys])
            pairs.append(dict(scale=scale,stage=stage,condition=cond,baseline=baseline,baseline_condition=bcond,task=task,metric=m,n=len(keys),delta=aa[:,0].sum()/aa[:,1].sum()-bb[:,0].sum()/bb[:,1].sum(),ci_low=lo,ci_high=hi))
    for (scale,stage,cond,field),data in macros.items():
        for baseline,bcond in [(parent_labels(stage),cond),(stage,{'laws':'closed','laws_cases':'laws'}.get(cond))]:
            ref=macros.get((scale,baseline,bcond,field))
            if ref is None:continue
            keys=sorted(data.keys()&ref.keys());groups,targets,pred=zip(*(data[k] for k in keys))
            delta,lo,hi=paired(targets,pred,[ref[k][2] for k in keys],groups,strata=[stratum(k) for k in keys])
            pairs.append(dict(scale=scale,stage=stage,condition=cond,baseline=baseline,baseline_condition=bcond,task='cail',metric=field+'_macro_f1',n=len(keys),delta=delta,ci_low=lo,ci_high=hi))
    grouped=collections.defaultdict(dict)
    for row in metrics:
        name,_,seed=row['stage'].partition('@')
        if name not in ('sft','cpt_sft') or row['value'] is None:continue
        grouped[row['scale'],name,row['condition'],row['task'],row['metric']][int(seed or '7')]=row['value']
    sensitivity=[]
    for (scale,stage,cond,task,metric),values in grouped.items():
        sensitivity.append(dict(scale=scale,stage=stage,condition=cond,task=task,metric=metric,
            seeds=','.join(map(str,sorted(values))),n_seeds=len(values),mean=np.mean(list(values.values())),
            sample_std=np.std(list(values.values()),ddof=1) if len(values)>1 else None))
    csvfile(W/'results/training_seed_summary.csv',sensitivity)
    csvfile(W/'results/metrics.csv',metrics);csvfile(W/'results/paired_delta.csv',pairs);csvfile(W/'results/cost.csv',costs)
if __name__=='__main__':main()
