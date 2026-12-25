"""Decide the development roster solely on the internal validation records."""
from common import *
import numpy as np
from seal import stage,verify
from compare import paired
seeds=[7,42,2026]
def choose():
 from standard import groups
 assert not stage('dev').exists()
 stats={};arms=[];wins={}
 policy=read('results/policy.json')
 for scale in ['4B','27B']:
  choices=groups(scale)
  metrics=stats[scale]={}
  for name,tags in choices.items():
   m=metrics[name]={}
   for mode in ['closed','three','upgraded']:
    arrays=[list(rows(Path('results/standard')/t/(mode+'.jsonl'))) for t in tags]
    assert all(len(a)==54 and [r['id'] for r in a]==[r['id'] for r in arrays[0]] for a in arrays)
    totals=[sum(r['strict'] for r in a) for a in arrays]
    m[mode]=dict(totals=totals,mean=float(np.mean(totals)),sd=float(np.std(totals)),refusals=[sum(r['refusal'] for r in a) for a in arrays])
   m['synthetic']=[policy[t]['missing']['refusal'] for t in tags]
  def winner(mode):
   def order(k):
    v=metrics[k][mode]
    return (v['mean'],-v['sd'],min(metrics[k]['synthetic']))
   return max((k for k in choices if k!='base' and max(metrics[k][mode]['refusals'])<=1),key=order)
  c=winner('closed');p=winner('upgraded')
  wins[scale]={'closed':c,'upgraded':p}
  for group in dict.fromkeys(['base',c,p]):
   for mode in ['closed','three','upgraded']:
    if group not in ['base',p] and mode!='closed':continue
    role='control'
    if mode=='closed' and group in ['base',c]:role='closed'
    if mode=='upgraded' and group in ['base',p]:role='pipeline'
    arm=dict(name=f'{scale}_{group}_{mode}',mode=mode,tags=choices[group],guard=True,role=role)
    if group!='base':arm.update(baseline=f'{scale}_base_{mode}')
    elif mode=='upgraded':arm.update(baseline=f'{scale}_base_three')
    arms.append(arm)
  if scale=='27B':
   for group in ['base',p]:
    arms.append(dict(name=f'{scale}_{group}_verified',mode='verified',tags=choices[group],guard=True,role='control',baseline=f'{scale}_{group}_upgraded'))
 save('results/standard/selection.json',dict(stats=stats,selected=wins))
 save('configs/dev_arms.json',dict(seeds=seeds,batch=4,arms=arms))
 print(wins)
def lock():
 cfg=verify('dev')
 assert not stage('test').exists()
 summary=read('results/dev/summary.json')
 winners={}
 for role in ['closed','pipeline']:
  candidates=[a for a in cfg['arms'] if a['role']==role]
  def order(a):
   m=summary[a['name']]
   return (m['screen'],m['mean'],-m['sd'])
  a=max(candidates,key=order)
  winners[role]=dict(arm=a['name'],tag=a['tags'][0],mode=a['mode'],risk=summary[a['name']]['screen'])
 cfg.update(selected=winners,development=digest('results/dev/summary.json'),dev_seal=digest(stage('dev')))
 save('configs/test_arms.json',cfg)
 print(winners)
if __name__=='__main__':{'dev':choose,'test':lock}[sys.argv[1]]()
