"""Estimate token-weighted held-out PPL differences by paired document bootstrap."""
import csv
import json
import numpy as np
from pack import W


def compare(stages=('base','cpt'),filename='ppl_paired_dev.csv'):
    rows=[]
    for scale in ['test2','test3']:
        root=W/'results/ppl'/scale
        if not all((root/f'{s}.json').exists() for s in stages):continue
        base,cpt=[json.loads((root/f'{s}.json').read_text()) for s in stages]
        assert base['tokenizer_sha256']==cpt['tokenizer_sha256']
        for source,first in base['sources'].items():
            second=cpt['sources'][source]
            a={r['id']:r for r in first['items']};b={r['id']:r for r in second['items']}
            assert a.keys()==b.keys() and all(a[k]['targets']==b[k]['targets'] for k in a)
            keys=sorted(a);n=len(keys)
            counts=np.array([a[k]['targets'] for k in keys])
            nll=np.array([[a[k]['nll'],b[k]['nll']] for k in keys])*counts[:,None]
            generator=np.random.default_rng(7)
            sample=generator.integers(0,n,size=(10000,n))
            ratios=np.exp(nll[sample].sum(1)/counts[sample].sum(1)[:,None])
            lo,hi=np.quantile(ratios[:,1]-ratios[:,0],[.025,.975])
            rows.append(dict(scale=scale,source=source,n=n,targets=counts.sum(),
                **{stages[0]:first['ppl'],stages[1]:second['ppl']},
                delta=second['ppl']-first['ppl'],ci_low=lo,ci_high=hi))
    if rows:
        with (W/'results'/filename).open('w') as f:
            out=csv.DictWriter(f,fieldnames=rows[0]);out.writeheader();out.writerows(rows)


def main():
    compare()
    compare(('cpt','cpt_full'),'ppl_full_vs_milestone.csv')


if __name__=='__main__':main()
