"""Read-only audit of direct citations, prompt visibility and adoption in committed panels."""
import csv,json,collections
from pathlib import Path
from pack import W,digest
from laws import sha
from locked_series import panel_done
from visible_citations import replay
from score import cite,refs,citation,records,measures,csvfile

def load(name):
    return json.loads((W/name).read_text())

def main():
    (W/'results/progress').mkdir(exist_ok=True)
    lock=load('configs/final_lock.json')
    for name,h in lock['code'].items():
        assert digest(W/'src'/name)==h
    for name,key in [('configs/legal_aliases.json','alias_hash'),('splits/locked_test_inputs.jsonl','input_hash'),('splits/test_gold.jsonl','gold_hash'),('results/retriever_selection.json','retriever_selection_hash')]:
        assert digest(W/name)==lock[key]
    inputs={r['id']:r for r in records(W/'splits/locked_test_inputs.jsonl')}
    gold={r['id']:r for r in records(W/'splits/test_gold.jsonl') if r['id'] in inputs}
    assert gold.keys()==inputs.keys()
    sel=load('results/retriever_selection.json')
    allrows=[]; audit=[];files={}
    for scale,stage,conditions in lock['combinations']:
        for cond in conditions.split(','):
            if not panel_done(lock,sel,list(inputs),scale,stage,cond):continue
            receipt,=(W/'results/test'/scale/stage/cond).glob('*/complete.json')
            files[str(receipt.relative_to(W))]=digest(receipt)
            counts=collections.defaultdict(collections.Counter)
            pools=collections.defaultdict(list)
            for row in records(receipt.parent/'predictions.jsonl'):
                k=row['id'];src=row['source']
                assert row['group_id']==inputs[k]['group_id'] and src==inputs[k]['source']
                task=row['task'] if src=='LawBench' else src
                for metric,value in measures(row,gold[k]).items():
                    pools[task,metric].append(value)
                if cond=='closed' or src not in ('stard','cases'):continue
                target={y for x in gold[k]['gold'] if (y:=citation(cite(x)))}
                if not target:continue
                question=inputs[k]['question']
                data=json.loads((Path(sel['cache'][cond])/(sha(question)+'.json')).read_text())
                hits=data['hits'][sel['method']][:sel['k']]
                retrieved=set()
                for hit in hits:
                    ref=citation(cite(hit['name']))
                    if ref:retrieved.add(ref)
                    retrieved.update(refs(hit['name']+'\n'+hit['body']))
                visible=replay(row,question,hits)
                found=bool(visible & target)
                adopted=bool(refs(row['prediction']) & target)
                state='visible' if found else 'truncated' if retrieved & target else 'absent'
                counts[src][state+('_correct' if adopted else '_miss')]+=1
            for (task,metric),values in sorted(pools.items()):
                num,den=map(sum,zip(*values))
                allrows.append(dict(scale=scale,stage=stage,condition=cond,task=task,metric=metric,n=len(values),num=num,den=den,value=num/den if den else 'NA'))
            for src,c in counts.items():
                fields={s+'_'+a:c[s+'_'+a] for s in ['absent','truncated','visible'] for a in ['correct','miss']}
                assert sum(fields.values())==len(pools[src,'citation_micro_f1'])
                audit.append(dict(scale=scale,stage=stage,condition=cond,source=src,n=sum(fields.values()),**fields))
            print('audited',scale,stage,cond,flush=True)
    for name,rows in [('interim_task_scores',allrows),('interim_evidence',audit)]:
        target=W/f'results/progress/{name}.csv';tmp=target.with_suffix('.tmp')
        csvfile(tmp,rows);tmp.replace(target)
    (W/'results/progress/receipts.json').write_text(json.dumps(files,indent=2))
if __name__=='__main__':main()
