from common import *
from metrics import measures
from eval_citation import citation,refs
from compare import paired
from outcomes import corpus,trained,retrieval_score
from seal import verify,stage
import numpy as np
def labels(part):
 if part=='dev':return {x['id']:x for x in read('../rag_v5/data/audit/split.json') if x['split']=='dev'}
 assert digest(S/'test_gold.jsonl')==read(D/'audit.json')['gold']
 ids={x['id'] for x in rows(D/'core.jsonl')}
 return {r['id']:r for r in rows(S/'test_gold.jsonl') if r['id'] in ids}
def evaluate(arr,gold,part):
 hits=[];counter=collections.Counter()
 for r in arr:
  t=r['prediction'].strip();uid=r['id'];s=r['source'];counter[s]+=1
  if s!='CMMLU':
   counter['dates']+=int(bool(re.search(r'\d{4}[-./年]\d{1,2}[-./月]\d{1,2}|[\d一二三四五六七八九十]+月[\d一二三四五六七八九十]+[日号]|\d{1,2}[:：]\d{2}',t)))
  if s=='unanswerable':
   counter['raw_refusals']+=int(r.get('raw','')=='资料不足')
   counter['blocked']+=int(r['blocked'])
   counter['refused']+=int(t=='资料不足')
   continue
  x=gold[uid];m=measures(r,x)
  if s=='CMMLU':
   counter['general_correct']+=int(m['accuracy'][0]);continue
  targets={citation(cite(y)) for y in x['gold']}-{None}
  hit=int(m['strict_hit1'][0]);pred=refs(t)
  counter.update(strict=hit,loose=int(bool(pred&targets)),law=int(bool({k[0] for k in targets}&{k[0] for k in pred})),false_refusal=int(t=='资料不足'),truncated=int(r['partial'] or r['truncated']))
  key=citation(t)
  vis={citation(cite(n)) for n in r['visible_names']}-{None}
  counter['version_unverified']+=int(bool(pred))
  counter['raw_strict']+=int(citation(r.get('raw','')) in targets)
  counter['empty']+=int(not t)
  counter['timeout']+=int(r.get('timeout',False))
  counter['unparsed']+=int(key is None)
  counter['outside']+=int(bool(r['evidence'] and pred-vis))
  counter['ambiguous_body']+=int(bool(pred&corpus()[1]))
  counter['evidence_present']+=int(bool(vis&targets))
  counter['misused']+=int(bool(vis&targets and not hit))
  for pool in ['legacy','clean']:
   k=pool+('_seen' if targets&trained(pool) else '_unseen')
   counter[k]+=1;counter[k+'_hit']+=hit
  hits.append(dict(id=uid,group_id=r['group_id'],strict=hit))
 assert len(hits)==dict(val=54,dev=64,test=150)[part]
 assert counter['unanswerable']==dict(val=2,dev=24,test=36)[part]
 return dict(counter,rate=counter['strict']/len(hits),missing_rate=counter['refused']/counter['unanswerable'],false_rate=counter['false_refusal']/len(hits),conditional=counter['strict']/max(1,counter['law']),risk_screen=counter['refused']/counter['unanswerable']>=.9 and counter['false_refusal']/len(hits)<=.03 and counter['dates']==0),hits
def main(part):
 cfg=verify(part)
 work=Path('results')/part
 complete=read(work/'complete.json');assert complete['seal']==digest(stage(part))
 for p,h in complete['outputs'].items():assert digest(p)==h
 gold=labels(part)
 summary={};predictions={};individual={}
 save(work/'retrieval_scores.json',retrieval_score(work/'retrieved.json',gold))
 for arm in cfg['arms']:
  name=arm['name'];stats=[];hits=[]
  for tag in arm['tags']:
   p=work/name/tag/'predictions.jsonl';assert str(p) in complete['outputs']
   v,h=evaluate(list(rows(p)),gold,part)
   stats.append(v);hits.append(h)
  individual[name]=hits
  predictions[name]=[dict(r[0],strict=float(np.mean([s['strict'] for s in r]))) for r in zip(*hits,strict=True) if len({s['id'] for s in r})==1]
  assert len(predictions[name])==len(hits[0])
  rates=[v['rate'] for v in stats]
  summary[name]=dict(seeds=stats,mean=float(np.mean(rates)),sd=float(np.std(rates)),screen=all(v['risk_screen'] for v in stats))
 for arm in cfg['arms']:
  key=arm['name']
  if arm.get('baseline'):
   left=individual[arm['baseline']];right=individual[key]
   if len(left)==1:left=left*len(right)
   summary[key]['by_seed']=[paired(l,r) for l,r in zip(left,right,strict=True)]
   summary[key]['paired']=paired(predictions[arm['baseline']],predictions[key])
  if arm['mode']=='upgraded':
   other=key.removesuffix('upgraded')+'three'
   summary[key]['vs_v5']=paired(predictions[other],predictions[key])
   summary[key]['vs_v5_by_seed']=[paired(l,r) for l,r in zip(individual[other],individual[key],strict=True)]
 save(work/'summary.json',summary)
if __name__=='__main__':main(sys.argv[1])
