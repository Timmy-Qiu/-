"""Paired macro-F1, recomputing per-label denominators for each resampled set of cases."""
import numpy as np
def sufficient(golds,preds,labels):
    codes={a:i for i,a in enumerate(labels)}
    values=np.zeros((len(preds),len(labels),2),dtype=np.float64)
    for i,(g,p) in enumerate(zip(golds,preds)):
        g,p=set(g),set(p)
        for a in g& p:values[i,codes[a],0]+=2
        for a in g:values[i,codes[a],1]+=1
        for a in p:values[i,codes[a],1]+=1
    return values
def macro(v):
    den=v[...,1];valid=den>0
    return (np.divide(v[...,0],den,out=np.zeros_like(den),where=valid).sum(-1)/valid.sum(-1).clip(min=1))
def paired(gold,a,b,groups,replicates=10000,strata=None):
    labels=sorted({str(x) for seq in [*gold,*a,*b] for x in seq})
    clean=lambda rows:[[str(v) for v in r] for r in rows]
    av=sufficient(clean(gold),clean(a),labels);bv=sufficient(clean(gold),clean(b),labels)
    names,inv=np.unique(groups,return_inverse=True);n=len(names)
    grouped=np.zeros((n,len(labels),4));np.add.at(grouped,inv,np.concatenate([av,bv],axis=2))
    strata=['all']*len(groups) if strata is None else strata
    bins={}
    by_group={}
    for index,stratum in zip(inv,strata,strict=True):
        if index in by_group and by_group[index]!=stratum:
            raise ValueError('case group spans bootstrap strata')
        by_group[index]=stratum
    for index,stratum in sorted(by_group.items()):
        bins.setdefault(stratum,[]).append(index)
    result=[];rng=np.random.default_rng(7)
    for start in range(0,replicates,100):
        size=min(100,replicates-start)
        weights=np.zeros((size,n))
        for indices in bins.values():
            count=len(indices)
            weights[:,indices]=rng.multinomial(count,[1/count]*count,size=size)
        v=(weights@grouped.reshape(n,-1)).reshape(len(weights),len(labels),4)
        result.extend(macro(v[:,:,:2])-macro(v[:,:,2:]))
    point=float(macro(av.sum(0))-macro(bv.sum(0)));return point,*np.quantile(result,[.025,.975])
