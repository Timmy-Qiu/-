"""Compare validated checkpoints on identical development tokens across training seeds."""
import csv
import json
from statistics import mean,stdev
from pack import W,digest
from series import checkpoint


def save(name, rows):
    path=W/'results'/name;tmp=path.with_suffix('.part')
    with tmp.open('w') as f:
        out=csv.DictWriter(f,fieldnames=rows[0]);out.writeheader();out.writerows(rows)
    tmp.replace(path)


def main():
    detail=[];summary=[]
    for scale in ('test2','test3'):
        scores={}
        for stage in ('cpt','sft','cpt_sft'):
            records=[]
            for seed in (7,17,42):
                ck=checkpoint(scale,stage,seed)
                if ck is None:continue
                end=json.loads((ck.parent/'complete.json').read_text())
                info=json.loads((ck.parent/'parent.json').read_text())
                vals=[r for line in (ck.parent/'events.jsonl').read_text().splitlines() if 'dev_nll' in (r:=json.loads(line))]
                selected=next(r for r in vals if r['step']==int(ck.name.split('-')[-1]))
                assert abs(selected['dev_nll']-end['best_nll'])<1e-9 and abs(min(r['dev_nll'] for r in vals)-end['best_nll'])<1e-9
                row=dict(scale=scale,stage=stage,seed=seed,freeze=info['freeze'],targets=end['targets'],
                         step=selected['step'],best_dev_nll=end['best_nll'],adapter_sha256=digest(ck/'adapter_model.safetensors'))
                records.append(row);detail.append(row);scores[stage,seed]=row
            if records:
                assert len({(r['freeze'],r['targets']) for r in records})==1
                values=[r['best_dev_nll'] for r in records]
                summary.append(dict(scale=scale,measure=stage,seeds=','.join(str(r['seed']) for r in records),
                    n=len(values),mean=mean(values),sample_sd=stdev(values) if len(values)>1 else ''))
        seeds=[s for s in (7,17,42) if ('sft',s) in scores and ('cpt_sft',s) in scores]
        if seeds:
            delta=[]
            for seed in seeds:
                a=scores['cpt_sft',seed];b=scores['sft',seed]
                assert a['freeze']==b['freeze'] and a['targets']==b['targets']
                delta.append(a['best_dev_nll']-b['best_dev_nll'])
            summary.append(dict(scale=scale,measure='cpt_sft_minus_sft',seeds=','.join(map(str,seeds)),
                           n=len(seeds),mean=mean(delta),sample_sd=stdev(delta) if len(delta)>1 else ''))
    save('dev_seed_nll.csv',detail);save('dev_seed_nll_summary.csv',summary)


if __name__=='__main__':main()
