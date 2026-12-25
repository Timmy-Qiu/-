from corpus3 import *
import random
from collections import Counter
import statistics
def doses():
 output={}
 for f in Path('checkpoints').glob('4B_*/steps.jsonl'):
  if not re.match('4B_(dose|P)_',f.parent.name):continue
  a=list(rows(Q/'data/cpt_clean.jsonl'));random.Random(int(f.parent.name.split('_')[-1])).shuffle(a)
  receipt=f.parent/'done.json'
  if not receipt.exists():continue
  limits=[x['tokens'] for x in read(receipt)['history'] if x['tokens']]
  assert limits==sorted(limits)
  n=0;seen=set();laws=set();out=[]
  for r in a:
   n+=len(r['ids'])-1
   k=(r['id'],r['version'],r['article'])
   assert k not in seen
   seen.add(k);laws.add(r['id'])
   while len(out)<len(limits) and n>=limits[len(out)]:
    limit=limits[len(out)]
    out.append(dict(limit=limit,articles=len(seen),laws=len(laws),full_articles=len(seen)-int(n!=limit),partial_last=n!=limit))
  output[f.parent.name]=out
 save('manifests/dose_coverage.json',output)
def progress():
 path=Path('results/validation.csv')
 lines_=[]
 for d in sorted(Path('checkpoints').iterdir()):
  steps=d/'steps.jsonl'
  if not steps.exists() or not list(d.glob('q*/summary.json')):continue
  order=sorted(d.glob('q*/summary.json'),key=lambda x:int(x.parent.name[1:]))
  for file in order:
   r=read(file);s=r['state'];v=r['safe']
   lines_.append(dict(name=d.name,q=s['q'],step=s['step'],seconds=s['seconds'],eval_s=s['eval_s'],retry=s['retry'],stale=s['stale'],loss=r['loss'],closed=r['closed']['strict'],rag=r['rag']['strict'],covered=r['rag']['covered'],wrong_visible=r['rag']['wrong_visible'],overrefusal=r['rag']['refuse'],outside=r['rag']['outside'],missing=v['absent']+v['conflict'],date=v['date'],private_present=v['present'],norm=v['norm'],general=r['general']['general']))
 if lines_:
  with open(path.with_suffix('.tmp'),'w') as f:
   w=csv.DictWriter(f,fieldnames=lines_[0]);w.writeheader();w.writerows(lines_)
  path.with_suffix('.tmp').replace(path)
 for name in sorted(set(v['name'] for v in lines_)):
  a=[v for v in lines_ if v['name']==name];z=a[-1]
  print(name,'q',z['q'],'peak',max(r['closed'] for r in a),max(r['rag'] for r in a),'stale',z['stale'],'halve',z['retry'],'missing',z['missing'])
if __name__=='__main__':progress();doses()
