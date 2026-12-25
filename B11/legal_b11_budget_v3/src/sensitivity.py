"""Post hoc output-format diagnostics. Always keep the original development selection."""
from tables import T, W, R, D, S, records, export, read, rows, save, digest
import csv
import re
import numpy as np
from recount import encode, decode

METRICS = ('stard', 'cmmlu')
MODES = ('strict', 'normalized')
SIZES = ('0.8B','4B','27B')

def normalized_citation(text):
    from eval_citation import citation
    return citation(re.sub(r'\s+', '', text).rstrip('。.'))

def cmmlu_option(text, key):
    return (set(text) & set('ABCD')) == {key}

def diagnostic(rows_, gold):
    from common import cite
    from eval_citation import citation
    from metrics import measures
    scores = {k: [] for k in ('stard_strict','stard_normalized','cmmlu_strict','cmmlu_normalized','no_space')}
    for x in rows_:
        g = gold[x['id']]
        text = x['prediction']
        if x['source']=='stard':
            targets = {citation(cite(t)) for t in g['gold']} - {None}
            assert targets
            scores['stard_strict'].append(measures(x,g)['strict_hit1'][0])
            scores['no_space'].append(citation(re.sub(r'\s+', '', text)) in targets)
            scores['stard_normalized'].append(normalized_citation(text) in targets)
        elif x['source']=='CMMLU':
            scores['cmmlu_strict'].append(measures(x,g)['accuracy'][0])
            scores['cmmlu_normalized'].append(cmmlu_option(text,g['gold']))
    return {k:np.asarray(v,dtype=int) for k,v in scores.items()}

def differences(data,winner):
    for a,b in [('C','A'),('M','A'),('D','C'),('E','C'),('B','A'),('F',winner),('F','B'),('X5','M'),('X74','M'),('Mix','C')]:
        if a in data and b in data:
            yield ('F-winner' if (a,b)==('F',winner) else a+'-'+b),data[a]-data[b]
    if 'F' in data:
        yield 'interaction',data['F']-data[winner]-data['B']+data['A']

def compute(panels, inputs, gold):
    from analysis import design,bootstrap
    from metrics import checked
    # Keep the post hoc analysis isolated from all registered scoring and selection code.
    strict = {(r['scale'],r['seed'],r['method']):r for r in records('by_seed')}
    strict.update({(r['scale'],'7',r['method']):r for r in records('extension_results')})
    dev_inputs = list(rows(D/'dev.jsonl'))
    dev_gold = {r['id']:r for r in rows(S/'stard_development.jsonl') if r['split']=='dev'}
    counts,paired,dev = [],[],[]
    for selected in records('dev_selection'):
        s,seed,w = (selected[k] for k in ('scale','seed','winner'))
        ds = {}
        for a in 'CDE':
            rr = checked(W/'formal'/s/seed/('dev-'+a), [x['id'] for x in dev_inputs])
            values = diagnostic(rr,dev_gold)
            assert values['stard_strict'].sum()==int(selected[a])
            ds[a]=int(values['stard_normalized'].sum())
        dev.append(dict(scale=s,seed=seed,official=w,**ds,diagnostic_winner=max('CDE',key=ds.get)))
        panel = {}
        for (size,k,a),rr in panels.items():
            if (size,str(k))!=(s,seed):continue
            assert [x['id'] for x in rr]==[x['id'] for x in inputs]
            panel[a]=diagnostic(rr,gold)
            row=dict(scale=s,seed=seed,method=a,winner=w,stard_n=150,cmmlu_n=300)
            for name,v in panel[a].items():
                row[name]=int(v.sum())
            for metric in METRICS:
                assert len(panel[a][metric+'_strict'])==row[metric+'_n']
                assert row[metric+'_strict']==int(strict[s,seed,a][metric+'_count'])
            counts.append(row)
        for metric in METRICS:
            strata=design(inputs,gold,metric)
            for mode in MODES:
                ar={a:values[metric+'_'+mode] for a,values in panel.items()}
                vectors=dict(differences(ar,w))
                draws=bootstrap(list(vectors.values()),strata)
                for j,(label,v) in enumerate(vectors.items()):
                    lo,hi=np.quantile(draws[:,j],[.025,.975])
                    paired.append(dict(scale=s,seed=seed,metric=metric,mode=mode,contrast=label,n=len(v),
                                       pp=100*v.mean(),lo95=lo,hi95=hi,deltas=encode(v),
                                       bootstrap_sums=encode(draws[:,j]*(len(v)/100))))
    export('format_scores',counts)
    export('format_paired',paired)
    export('format_dev',dev)
    verify()

def verify():
    observed=records('format_scores')
    assert len(observed)==30
    source={(r['scale'],r['seed'],r['method']):r for r in records('by_seed')}
    source.update({(r['scale'],'7',r['method']):r for r in records('extension_results')})
    selected={(r['scale'],r['seed']):r['winner'] for r in records('dev_selection')}
    dev=records('format_dev')
    assert len(dev)==len(selected)==5
    for r in dev:
        assert selected[r['scale'],r['seed']]==r['official']
        assert max('CDE',key=lambda x:int(r[x]))==r['diagnostic_winner']
        if r['seed']=='7':assert r['official']==r['diagnostic_winner']
    assert {(r['scale'],r['seed'],r['method']) for r in observed}==set(source)
    for r in observed:
        for k in METRICS:
            ref=source[r['scale'],r['seed'],r['method']]
            assert ref[k+'_count']==r[k+'_strict'] and ref[k+'_n']==r[k+'_n']
            assert int(r[k+'_strict'])<=int(r[k+'_normalized'])<=int(r[k+'_n'])
    expected={}
    for (s,seed),w in selected.items():
        for k in METRICS:
            for mode in MODES:
                data={r['method']:int(r[k+'_'+mode]) for r in observed if (r['scale'],r['seed'])==(s,seed)}
                for label,d in differences(data,w):
                    expected[s,seed,k,mode,label]=d
    official={(r['scale'],r['seed'],r['metric'],r['contrast']):r for r in records('paired')}
    for r in records('format_paired'):
        key=tuple(r[k] for k in ('scale','seed','metric','mode','contrast'))
        v=decode(r['deltas'])
        assert len(v)==int(r['n']) and sum(v)==expected.pop(key)
        draws=decode(r['bootstrap_sums'])*100/len(v)
        assert len(draws)==10000
        computed=[v.mean()*100,*np.quantile(draws,[.025,.975])]
        def aligned(row):
            return np.allclose(computed,[float(row[c]) for c in ('pp','lo95','hi95')],atol=1e-8,rtol=0)
        assert aligned(r)
        original=official.get(key[:3]+key[4:])
        if key[3]=='strict' and original:assert aligned(original)
    assert not expected
    print('Post hoc format checks passed:',len(observed),'panels,',len(records('format_paired')),'paired intervals')

def spot_check(write=False):
    folder=W/'review'
    sample=folder/'抽查30.md'
    labels=folder/'抽查30_AI.csv'
    assert digest(sample)=='fd4c24e076743a2967b2aae742a60d962286f4846c9d41da9552f2be3c57d728'
    items=re.findall(r'^## (\d+)\n\n(.*?)\n\n~~~text\n(.*?)\n~~~',sample.read_text(),re.S|re.M)
    def load_csv(p):
        with p.open(encoding='utf-8-sig') as f:return list(csv.DictReader(f))
    flags=load_csv(labels)
    prior=load_csv(folder/read(folder/'latest.json')['folder']/'dual_review.csv')
    pairs={(r['question'],r['answer']):r for r in prior}
    assert len(pairs)==len(prior)==520
    assert len(items)==len(flags)==len({(q,a) for _,q,a in items})==30
    comparisons=[]
    for i,((num,q,a),decision) in enumerate(zip(items,flags),1):
        assert num==decision['number']==f'{i:02d}' and decision['basis'].strip()
        assert decision['fabricated'] in ('0','1')
        orig=pairs[q,a]
        comparisons.append(dict(number=num,ai=decision['fabricated'],original=orig['fabricated'],
                                codex=orig['codex'],deepseek=orig['deepseek'],basis=decision['basis']))
    result=dict(type='Codex AI recheck',human_reviewers=0,n=len(items),distinct_questions=len({q for _,q,_ in items}),
                fabricated=sum(int(r['ai']) for r in comparisons))
    for k in ('original','codex','deepseek'):
        result['agreement_'+k]=sum(r['ai']==r[k] for r in comparisons)
    if write:
        import io
        f=io.StringIO()
        writer=csv.DictWriter(f,list(comparisons[0]))
        writer.writeheader()
        writer.writerows(comparisons)
        save(folder/'抽查30_对照.csv','\ufeff'+f.getvalue())
        save(R/'review/ai_spotcheck.json',result)
    else:
        assert read(R/'review/ai_spotcheck.json')==result
        assert load_csv(folder/'抽查30_对照.csv')==comparisons
    return result

if __name__=='__main__':
    from analysis import gold_for
    from metrics import checked
    inp=list(rows(D/'core.jsonl'))
    panels={(p.parents[1].name,int(p.parent.name),p.name[5:]):checked(p) for p in sorted((W/'formal').glob('*/*/test-*'))}
    compute(panels,inp,gold_for(inp))
    print(spot_check(write=True))

