"""Reconstruct training curves and internal comparisons using committed checkpoints only."""
from paired3 import *
from progress3 import progress
import io
def table(path,data):
 if not data:return
 f=io.StringIO();w=csv.DictWriter(f,fieldnames=list(data[0]));w.writeheader();w.writerows(data);save(path,f.getvalue())
def evidence():
 results=[];groups=collections.defaultdict(dict);slates={}
 for p in sorted(Path('results/train_audit').glob('*.json')):
  z=read(p);tag=z['name'];d=Path('checkpoints')/tag
  cfg=read(d/'config.json');done=read(d/'done.json')
  assert cfg['identity']==done['identity'] and z['steps']==done['step']
  rows_={};parts=[]
  for track,b in z['best'].items():
   q=b['q'];s=read(d/f'q{q}'/'summary.json')
   assert digest(b['path'])==b['sha256'] and b['strict']==s[track]['strict']
   safe=s['safe'];m=s[track];risk=done['best'][track]['score'][0]
   rows_.update({track+'_'+k:v for k,v in dict(q=q,strict=b['strict'],false_refusal=m['refuse'],outside=m['outside'],missing=safe['absent']+safe['conflict'],date=safe['date'],present=safe['present'],period=safe['norm'],general=s['general']['general'],eligible=risk,weights=b['path'],sha256=b['sha256']).items()})
  results.append(dict(id=tag,scale=cfg['scale'],seed=cfg['seed'],rank=cfg['rank'],arm=cfg['arm'],steps=z['steps'],training_s=z['training_s'],eval_s=z['eval_s'],peak=z['peak'],examples=sum(z['exposure'].values()),targets=sum(z['targets'].values()),tasks=js(z['exposure']),task_tokens=js(z['targets']),task_unique=js(z['unique']),**rows_))
  if cfg['arm'] in ('single','set') and cfg['rank']==8:
   f=d/'epoch1.pt';receipt=next(x for x in rows('logs/snapshots.jsonl') if x['name']==tag)
   assert receipt['sha256']==digest(f) and receipt['step']==34
   pairs=[(r['id'],r['prompt'],r['correct']) for r in rows(d/'order0.jsonl')]
   same=(cfg['scale'],cfg['seed'])
   assert slates.setdefault(same,pairs)==pairs
   groups[(cfg['scale'],cfg['arm'])][cfg['seed']]=d
 table('results/quality_internal.csv',results)
 pairs={}
 for scale in ('4B','27B'):
  a,b=[groups[(scale,arm)] for arm in ['set','single']]
  common=sorted(set(a)&set(b))
  if not common:continue
  for track in ['closed','rag']:
   x,y=[[hits(group[i]/'q4'/(track+'.jsonl'),val()) for i in common] for group in (a,b)]
   pairs[scale+'_'+track]=dict(seeds=common,**boot(val(),x,y))
 save('results/matched_internal.json',pairs)
def diag():
 data=[]
 for d in sorted(Path('results/diagnostic').glob('*/done.json')):
  for name,z in read(d)['stats'].items():
   data.append(dict(model=d.parent.name,mode=name,strict=z['strict'],guarded=z['guarded']['strict'],covered=z['covered'],wrong_visible=z['wrong_visible'],refuse=z['refuse'],outside=z['outside'],invalid=z['invalid'],multi_hit=z['multihit'],first=z['first_choice'],flips=z.get('flips'),tokens=z['tokens'],calls=z['calls'],seconds=z['seconds'],p95=z['p95']))
 table('results/ablation_retrieval.csv',data)
def cpt():
 d=Path('checkpoints/4B_dose_7');z=read(d/'done.json')
 coverage=read('manifests/dose_coverage.json')[d.name]
 a=[]
 for i,m in enumerate(z['history']):
  assert digest(d/(m['tag']+'.pt'))==m['hash']
  sft=Path('checkpoints')/('4B_D2_7_r8_dose'+m['tag'])
  downstream={}
  if (sft/'done.json').exists():
   assert read(sft/'config.json')['files'][str(d/(m['tag']+'.pt'))]==m['hash']
   downstream=read(sft/'q4/summary.json')
  a.append(dict(tokens=m['tokens'],law_count=m['articles'],article_count=coverage[i-1]['articles'] if i else 0,whole_articles=coverage[i-1]['full_articles'] if i else 0,ppl=m['ppl'],training_s=m['seconds'],checkpoint=m['hash'],fixed_closed=downstream.get('closed',{}).get('strict'),fixed_rag=downstream.get('rag',{}).get('strict')))
 table('results/cpt_doses.csv',a)
if __name__=='__main__':
 progress();evidence();diag();cpt()
