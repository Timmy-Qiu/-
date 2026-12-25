from corpus3 import *
seed=int(sys.argv[1])
phases={}
for k in 'MCPDE':
 d=Path(f'checkpoints/4B_{k}_{seed}')
 r=read(d/'done.json')
 weights=d/'end.pt'
 assert (r.get('weights') or r['history'][-1]['hash'])==digest(weights)
 phases[k]=dict(seconds=r['seconds'],eval=r.get('eval_s') or sum(x['eval_s'] for x in r['history']),steps=r['step'],tokens=r.get('targets',r.get('tokens')),sampling=r.get('sample_s',0),reference=r.get('ref_s',0),hash=digest(weights),parent=r.get('parent_hash'))
for k in 'CDE':assert phases[k]['parent']==phases['P' if k=='D' else 'M']['hash']
chains={k:sum(phases[a]['seconds'] for a in ('PD' if k=='D' else 'M'+k)) for k in 'CDE'}
save(f'results/time_{seed}.json',dict(phases=phases,chains=chains,unique_s=sum(x['seconds'] for x in phases.values())-(0 if seed==7 else phases['E']['sampling']),within={k:abs(s-3600)<=72 for k,s in chains.items()}))
print(chains)
