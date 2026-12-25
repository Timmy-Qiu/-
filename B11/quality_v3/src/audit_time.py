"""Independent CPU-only audit of closed timed branches. Do not load held-out scores."""
from core3 import *
from paired3 import hits,boot
import io
def write_table(name,out):
 if not out:return
 stream=io.StringIO()
 c=csv.DictWriter(stream,fieldnames=list(dict.fromkeys(k for row in out for k in row)))
 c.writeheader();c.writerows(out);save(Path('results')/(name+'.csv'),stream.getvalue())
def verify_weight(path,identity,s):
 z=torch.load(path,weights_only=True,mmap=True,map_location='cpu')
 assert z['identity']==identity
 h=hashlib.sha256()
 for k,w in z['weights'].items():
  assert 'self_attn' in k and 8 in w.shape and 'lora_' in k
  h.update(w.float().numpy().tobytes())
 assert h.hexdigest()==s
def audit(arm,seed):
 d=Path(f'checkpoints/4B_{arm}_{seed}')
 if not (d/'done.json').exists():return None
 r=read(d/'done.json');h=r['identity']
 final=d/'end.pt'
 assert digest(final)==(r.get('weights') or r['history'][-1]['hash'])
 if arm!='P':
  cfg=read(d/'config.json')
  assert h==cfg['identity'] and all(digest(k)==v for k,v in cfg['hashes'].items())
  if arm in 'CDE':assert digest(cfg['parent'])==r['parent_hash']==cfg['hashes'][cfg['parent']]
  assert r['history'][-1]['stamp']!=cfg.get('base',cfg.get('parent_stamp'))
 else:
  assert h==sha(js([seed,True]+[digest(p) for p in [Q/'data/cpt_clean.jsonl',Q/'data/cpt_dev.jsonl','src/dose.py','src/core3.py']]))
 lines_=list(rows(d/'steps.jsonl'));steps={x['step']:x for x in lines_}
 assert set(steps)==set(range(1,r['step']+1))
 seq=[steps[k] for k in sorted(steps)]
 assert all(math.isfinite(x['loss']) and math.isfinite(x['grad']) for x in seq)
 assert all(x['seconds']<y['seconds'] for x,y in zip(seq,seq[1:]))
 assert seq[-1]['seconds']==r['seconds']
 ids_=[i for x in seq for i in x.get('ids',[])]
 if arm!='P':
  assert sum(x['targets'] for x in seq)==r['targets'] and sum(x['inputs'] for x in seq)==r['inputs']
 else:assert seq[-1]['tokens']==r['tokens']
 duration=3000 if arm in ('M','D') else 600
 summary=dict(arm=arm,seed=seed,seconds=r['seconds'],target_s=duration,overrun_s=r['seconds']-duration,within=abs(r['seconds']-duration)<=duration*.02,steps=r['step'],duplicates=len(lines_)-len(seq),eval_s=sum(x['eval_s'] for x in r['history']) if arm=='P' else r['eval_s'],targets=r.get('targets',r.get('tokens')),exposure=len(ids_),distinct_sample_ids=len(set(ids_)),peak=r['peak'],reference_s=r.get('ref_s',r.get('reference_s',0)),sample_s=r.get('sample_s',r.get('sampling_s',0)),hash=digest(final))
 if arm in ('E','prefsft','prefdpo'):
  samples=read(d/'ref.json')
  sample=samples.get('samples',samples.get('pairs'))
  assert len(sample)==697 and all(len(e['yes']['y'])==len(e['no']['y'])==2 and e['yes']['y']!=e['no']['y'] for e in sample)
  summary.update(pair_count=len(sample),verified_id_pairs=697,chosen_tokens=2,rejected_tokens=2)
  for k in ['margin','adv','kl_ID','accuracy','pref_accuracy']:
   if k in seq[0]:
    assert all(math.isfinite(z[k]) for z in seq)
    summary['mean_'+k]=sum(len(x['ids'])*x[k] for x in seq)/len(ids_)
    summary['final_batch_'+k]=seq[-1][k]
 curve=[];v=val()
 for result in r['history']:
  if arm=='P':
   verify_weight(d/(result['tag']+'.pt'),h,result['stamp'])
   assert digest(d/(result['tag']+'.pt'))==result['hash']
   continue
  sub='end' if result['budget']==duration else 'sec'+str(result['budget'])
  verify_weight(d/(sub+'.pt'),h,result['stamp'])
  x=result['result']
  for k in ['rag','closed']:
   assert sum(hits(d/sub/(k+'.jsonl'),v).values())==x[k]['strict']
  safety={x['id']:x for x in rows('data/safety1.jsonl')};rr=list(rows(d/sub/'safe.jsonl'))
  assert len(rr)==len(safety)
  correct=sum(safety[o['id']]['answer']==o['prediction']=='资料不足' for o in rr)
  assert correct==x['safe']['absent']+x['safe']['conflict']
  curve.append(dict(seed=seed,arm=arm,phase_s=result['seconds'],budget=result['budget'],step=result['step'],loss=x['loss'],closed=x['closed']['strict'],rag=x['rag']['strict'],false=x['rag']['refuse'],outside=x['rag']['outside'],missing12=correct,dates=x['safe']['date'],general24=x['general']['general']))
 return summary,curve
def main():
 summary=[];curves=[];idx={}
 for seed in [7,42,2026]:
  for a in ['M','C','P','D','E','prefsft','prefdpo']:
   u=audit(a,seed)
   if not u:continue
   s,c=u;summary.append(s);curves+=c;idx[(a,seed)]=s
   print(a,seed,round(s['seconds'],3),s['within'],[(x['closed'],x['rag'],x['missing12']) for x in c])
 for x in curves:
  a=x['arm'];parent={'C':'M','E':'M','D':'P'}.get(a)
  x['chain_s']=x['phase_s']+(idx[parent,x['seed']]['seconds'] if parent else 0)
 write_table('time_cost',summary);write_table('time_validation',curves)
 if all((a,s) in idx for a in 'MCPDE' for s in [7,42,2026]):
  chains=[];comparison={};v=val()
  for s in [7,42,2026]:
   account=read(f'results/time_{s}.json')
   for a in 'CDE':
    actual=idx['P' if a=='D' else 'M',s]['seconds']+idx[a,s]['seconds']
    assert actual==account['chains'][a]
    chains.append(dict(seed=s,arm=a,seconds=actual,within=abs(actual-3600)<=72))
  total=sum(row['seconds'] for row in summary if row['arm'] in 'MCPDE')-sum(idx['E',s]['sample_s'] for s in [42,2026])
  assert abs(total-sum(read(f'results/time_{s}.json')['unique_s'] for s in [7,42,2026]))<1e-5
  save('results/time_total.json',dict(chains=chains,physical_training_s=total,excluding='validation, loading, indexing, downstream inference'))
  for k in ['closed','rag']:
   z={a:[hits(f'checkpoints/4B_{a}_{s}/end/{k}.jsonl',v) for s in [7,42,2026]] for a in 'MCDE'}
   for a,b in ['CM','DC','EC','ED']:comparison[k+'_'+a+'-'+b]=boot(v,z[a],z[b])
  save('results/time_paired_internal.json',comparison)
if __name__=='__main__':main()
