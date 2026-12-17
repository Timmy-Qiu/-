"""Paired secondary endpoints on the audited subset, without changing the final lock."""
import csv,json,collections
import numpy as np
from pack import W,digest
from score import records,measures,grouped_bootstrap,csvfile
from variants import parent_labels
from macro import sufficient,macro,paired
from score import cail_labels

R=W/'results/progress'
def main():
    lock=json.loads((W/'configs/final_lock.json').read_text())
    for name,h in lock['code'].items():assert digest(W/'src'/name)==h
    for name,key in [('splits/locked_test_inputs.jsonl','input_hash'),('splits/test_gold.jsonl','gold_hash')]:
        assert digest(W/name)==lock[key]
    inputs={r['id']:r for r in records(W/'splits/locked_test_inputs.jsonl')}
    gold={r['id']:r for r in records(W/'splits/test_gold.jsonl') if r['id'] in inputs}
    receipts=json.loads((R/'receipts.json').read_text())
    panels=collections.defaultdict(dict)
    summaries=[];deltas=[]
    with (R/'interim_task_scores.csv').open() as f:
        points={(r['scale'],r['stage'],r['condition'],r['task'],r['metric']):r for r in csv.DictReader(f)}
    for rel,h in receipts.items():
        receipt=W/rel;assert digest(receipt)==h
        fp=receipt.parent/'predictions.jsonl'
        assert digest(fp)==json.loads(receipt.read_text())['sha256']
        for row in records(fp):
            src=row['source'];k=row['id'];s=row['scale'];t=row['stage'];c=row['condition']
            if src in ('stard','cases'):continue
            task=row['task'] if src=='LawBench' else src
            for metric,value in measures(row,gold[k]).items():
                panels[s,t,c,task,metric][k]=value
            if src=='cail':
                try:parsed=json.loads(row['prediction'])
                except ValueError:parsed={}
                for field in ['charges','articles']:
                    target=gold[k]['gold'].get(field)
                    if not target:continue
                    pred=cail_labels(parsed,field) if isinstance(parsed,dict) else []
                    panels[s,t,c,task,field+'_macro_f1'][k]=([str(a) for a in target],[str(a) for a in pred])
    for (s,t,c,task,m),data in panels.items():
        macro_metric=m.endswith('_macro_f1')
        if macro_metric:
            g,p=zip(*data.values())
            labels=sorted({a for v in [*g,*p] for a in v})
            value=float(macro(sufficient(g,p,labels).sum(0)))
            summaries.append(dict(scale=s,stage=t,condition=c,task=task,metric=m,n=len(data),labels=len(labels),value=value))
        else:
            r=points[s,t,c,task,m]
            num,den=np.sum(list(data.values()),axis=0)
            assert int(r['n'])==len(data) and np.allclose([num,den],[float(r['num']),float(r['den'])])
        for parent,baseline in [(parent_labels(t),c),(t,{'laws':'closed','laws_cases':'laws'}.get(c))]:
            other=panels.get((s,parent,baseline,task,m))
            if other is None:continue
            assert data.keys()==other.keys()
            keys=sorted(data)
            groups=[inputs[k]['group_id'] for k in keys]
            strata=[gold[k]['gold'].get('penalty',{}).get('type','未知') if task=='cail' else inputs[k]['task'] for k in keys]
            if macro_metric:
                delta,lo,hi=paired([data[k][0] for k in keys],[data[k][1] for k in keys],[other[k][1] for k in keys],groups,strata=strata)
            else:
                a,b=[np.array([d[k] for k in keys]) for d in (data,other)]
                if not a[:,1].sum() or not b[:,1].sum():delta=lo=hi='NA'
                else:
                    delta=a[:,0].sum()/a[:,1].sum()-b[:,0].sum()/b[:,1].sum()
                    lo,hi=grouped_bootstrap(a,b,groups,strata)
            deltas.append(dict(scale=s,stage=t,condition=c,parent=parent,baseline=baseline,task=task,metric=m,n=len(keys),groups=len(set(groups)),delta=delta,lo=lo,hi=hi))
    for name,items in [('macro',summaries),('paired_secondary',deltas)]:
        path=R/(name+'.csv');temp=path.with_suffix('.part')
        csvfile(temp,items);temp.replace(path)
    print(len(receipts),'panels',len(summaries),'macro scores',len(deltas),'paired estimates including NA')
if __name__=='__main__':main()
