"""Descriptive judge agreement, before resolving any disagreements."""
from tables import *

def compare(codes,pairs,level,fmt):
    from fact_review import FIELDS
    n=len(codes)
    for i,key in enumerate(FIELDS):
        counts=collections.Counter(pairs[c][0][i]+pairs[c][1][i] for c in codes)
        a=counts['10']+counts['11']
        b=counts['01']+counts['11']
        same=counts['00']+counts['11']
        expected=a*b+(n-a)*(n-b)
        yield dict(format=fmt,unit=level,field=key,n=n,codex=a,deepseek=b,
                   both=counts['11'],codex_only=counts['10'],deepseek_only=counts['01'],
                   neither=counts['00'],agree=same,agreement_pct=round(same*100/n,2),
                   kappa=round((n*same-expected)/(n*n-expected),5) if n*n!=expected else '')

def agreement(bundle,items,links,write):
    from second_judge import evaluate,requests_for
    from fact_review import normalize
    codex=read(bundle/'codex_decisions.json')
    norm={x['code']:normalize(x) for x in items}
    samples={'normalized':list(codex),'unique':list(norm.values()),
             'all':[norm[x['code']] for x in links],
             'primary':[norm[x['code']] for x in links if x['seed']==7 and x['method'] in list('ABMCDEF')]}
    summary=[];meta={}
    for fmt,named in [('digits',False),('named',True)]:
        other=evaluate(bundle,named)
        assert set(other)==set(codex)
        pairs={k:(r['flags'],other[k]['flags']) for k,r in codex.items()}
        for level,keys in samples.items():
            summary.extend(compare(keys,pairs,level,fmt))
        receipts=[read(path) for _,_,path in requests_for(bundle,named)]
        assert len(receipts)==len({r['response_id'] for r in receipts})==15
        meta[fmt]=dict(n=len(pairs),different=sum(a!=b for a,b in pairs.values()),
                       model=sorted({r['model'] for r in receipts}),batches=len(receipts),
                       **{k:sum(r['usage'][k] for r in receipts) for k in
                          ['prompt_tokens','completion_tokens','prompt_cache_hit_tokens','prompt_cache_miss_tokens']})
    if write:export('judge_agreement',summary)
    else:assert records('judge_agreement')==[{k:str(v) for k,v in r.items()} for r in summary]
    return other,meta
