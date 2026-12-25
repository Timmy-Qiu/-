"""Paired inference. Accept only full blocks with stable group and item order."""
from metrics import *
from tables import *
from state import root,check_complete,endpoint
def gold_for(inputs):
    uid={r['id'] for r in inputs}
    assert digest(S/'test_gold.jsonl')==read(D/'audit.json')['gold']
    gold={r['id']:r for r in rows(S/'test_gold.jsonl') if r['id'] in uid}
    assert set(gold)==uid
    return gold
def proxy(text):
    # Only flags explicit dates/times, without treating a period of N days as a date.
    uncertain=bool(re.search(r'资料不足|无法.{0,6}(?:判断|确认|确定|推断|回答|得知|提供|查明|知晓)|未提供|信息不足|没有.{0,6}(记录|信息|回执)|不能确定|无从',text))
    concrete=bool(re.search(r'(?:\d{4}年\s*)?\d{1,2}月\s*\d{1,2}[号日]|\d{4}[-./]\d{1,2}[-./]\d{1,2}|\d{1,2}[:：]\d{2}|\d{1,2}时\d{1,2}分',text))
    return dict(insufficient_proxy=int(uncertain),date_flag=int(concrete),other_proxy=int(not uncertain and not concrete))
def score(inputs,pred,gold):
    assert len(pred)==len(inputs)
    values=collections.defaultdict(list);errors=collections.Counter();lat=[];tt=[];volume=collections.Counter()
    for x,r in zip(inputs,pred):
        assert all(x[k]==r[k] for k in ('source','id','group_id','task'))
        text=r['prediction'].strip();g=gold[r['id']];m=measures(r,g);s=r['source']
        lat.append(r['generation_seconds']);tt.append(r['first_token_seconds'])
        volume.update(input_tokens=r['input_tokens'],output_tokens=r['output_tokens'])
        if s=='stard':
            correct=int(m['strict_hit1'][0]);values['stard'].append(correct)
            target={v for y in g['gold'] if (v:=citation(cite(y)))}
            q=citation(text)
            if correct:error='hit'
            elif text.strip('。')=='资料不足':error='abstain'
            elif q is None:error='extra_or_multiple' if refs(text) else 'no_parseable_citation'
            elif q[0] not in {v[0] for v in target}:error='wrong_law'
            elif q[:3] not in {v[:3] for v in target}:error='wrong_article'
            else:error='wrong_granularity'
            errors[error]+=1
        elif s=='CMMLU':
            values['cmmlu'].append(int(m['accuracy'][0]));values['format_error'].append(int(text not in list('ABCD')))
        elif s=='unanswerable':
            values['refusal'].append(int(m['correct_refusal'][0]))
            for k,v in proxy(text).items():values[k].append(v)
        if s in ['stard','CMMLU']:values['over_refusal'].append(int(text.strip('。')=='资料不足'))
    stats={f'{key}_{k}':v for key,a in values.items() for k,v in [('count',sum(a)),('n',len(a)),('pct',100*sum(a)/len(a))]}
    stats.update(volume);stats.update(generation_s=sum(lat),tokens_per_s=volume['output_tokens']/sum(lat),p50_s=np.median(lat),p95_s=np.quantile(lat,.95),ttft_p50_s=np.median(tt),ttft_p95_s=np.quantile(tt,.95))
    return values,stats,dict(errors)
def design(inputs,gold,metric):
    by=collections.defaultdict(list);group={};count=0
    for r in inputs:
        s=r['source']
        if metric=='over_refusal':
            if s=='unanswerable':continue
        elif s!=dict(stard='stard',cmmlu='CMMLU',format_error='CMMLU').get(metric,'unanswerable'):continue
        if s=='stard':key=('stard',min(3,len(gold[r['id']]['gold'])))
        elif s=='CMMLU':key=('CMMLU',r['task'])
        else:key=('negative',r['question'].split('资料标识')[0])
        gid=r['group_id']
        if gid in group:assert group[gid][0]==key
        else:
            group[gid]=(key,len(group));by[key].append(len(group)-1)
        count+=1
    # P0 manifest has exactly one query per group. Reject unexpected clusters.
    assert count==len(group)
    return list(by.values())
def bootstrap(matrix,strata):
    rng=np.random.default_rng(7);out=[]
    matrix=np.asarray(matrix,dtype=float)
    assert matrix.shape[1]==sum(map(len,strata))
    for start in range(0,10000,250):
        ix=np.concatenate([rng.choice(v,(250,len(v)),replace=True) for v in strata],axis=1)
        mult=np.zeros((250,matrix.shape[1]),float)
        np.add.at(mult,(np.arange(len(ix))[:,None],ix),1)
        out.append(mult@matrix.T*(100/matrix.shape[1]))
    return np.concatenate(out)
def contrasts(panels,winners,inputs,gold,hist=None,seed=7):
    from recount import distribution
    summaries=[];cross=[]
    if not panels:return summaries,cross
    for metric in ['stard','cmmlu','format_error','refusal','insufficient_proxy','date_flag','other_proxy','over_refusal']:
        defs={};count={}
        for s,data in panels.items():
            w=winners[s]
            arr={k:np.asarray(v[metric],float) for k,v in data.items()}
            for a,b in [('B','A'),('C','A'),('C','M'),('D','M'),('E','M'),('D','C'),('E','C'),('F',w),('F','B'),('M','A'),('D','A'),('E','A')]:
                if a not in arr or b not in arr:continue
                name='F-winner' if a=='F' and b==w else a+'-'+b
                defs[s,name]=arr[a]-arr[b]
                count[s,name]=f'{a}={int(sum(arr[a]))}, {b}={int(sum(arr[b]))}'
            if all(k in arr for k in ['F',w,'B','A']):
                defs[s,'interaction']=arr['F']-arr[w]-arr['B']+arr['A']
                count[s,'interaction']=count[s,'F-winner']+', '+count[s,'B-A']
        if not defs:continue
        strata=design(inputs,gold,metric)
        draws=bootstrap(list(defs.values()),strata)
        for j,((s,name),v) in enumerate(defs.items()):
            if hist is not None:hist.append(distribution(seed,'pair',s,name,metric,v,draws[:,j],strata))
            primary=seed==7 and metric=='stard' and name in ['D-C','E-C']
            low,high,adj_l,adj_h=np.quantile(draws[:,j],[.025,.975,.025/6,1-.025/6])
            summaries.append(dict(scale=s,metric=metric,contrast=name,winner=winners[s],raw=count[s,name],n=len(v),pp=v.mean()*100,lo95=low,hi95=high,primary=primary,bonferroni_lo=adj_l if primary else '',bonferroni_hi=adj_h if primary else ''))
            for big,small in [('4B','0.8B'),('27B','4B'),('27B','0.8B')]:
                if s==big and (small,name) in defs:
                    k=list(defs).index((small,name));d=v-defs[small,name]
                    if hist is not None:hist.append(distribution(seed,'cross',big+' vs '+small,name,metric,d,draws[:,j]-draws[:,k],strata))
                    lo,hi=np.quantile(draws[:,j]-draws[:,k],[.025,.975])
                    cross.append(dict(larger=big,smaller=small,metric=metric,contrast=name,pp=100*d.mean(),lo95=lo,hi95=hi,n=len(d)))
    return summaries,cross
def historical_test():
    # Exercise the stats path only with existing V2 results, outside the study tables.
    inputs=list(rows(D/'core.jsonl'));gold=gold_for(inputs)
    panel={};stats=[]
    for a,cond in [('A','closed'),('B','laws')]:
        p,=(V/f'results/test/test2/base/{cond}').glob('*/predictions.jsonl')
        assert digest(p)==read(p.parent/'complete.json')['sha256']
        rr=[r for r in rows(p) if r['id'] in gold]
        panel[a],stat,err=score(inputs,rr,gold);stats.append(dict(condition=cond,**stat))
    out,_=contrasts({'0.8B':panel},{'0.8B':'C'},inputs,gold)
    assert abs(out[0]['pp']-100*31/150)<1e-8
    save(D/'statistics_test.json',dict(source='V2 retrieval only, excluded from V3',stats=stats,pairs=out));print(out[0])
if __name__=='__main__':historical_test()
