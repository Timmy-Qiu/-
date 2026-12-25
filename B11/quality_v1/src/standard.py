from suite import *
def groups(scale):
 out={'base':['A' if scale=='4B' else '27B_A']}
 for pool in (['old','clean','augmented','oof','injected'] if scale=='4B' else ['clean','all']):
  key='nf4all_clean_{}_5e-05_16' if pool=='all' else 'nf4_'+pool+'_{}_0.0001_16'
  out[pool]=[scale+'_'+key.format(seed) for seed in (7,42,2026)]
 return out
if __name__=='__main__':
 scale=sys.argv[1]
 val=[r for r in read('../rag_v5/data/audit/split.json') if r['split']=='val']
 cache=read('../rag_v5/data/val_hits.json')
 for key,tags in groups(scale).items():
  for tag in tags:
   if key!='base':assert Path('checkpoints',tag,'done.json').exists()
   path=Path('results/standard')/tag;path.mkdir(parents=True,exist_ok=True)
   modes=['closed','three','upgraded']
   if all((path/(mode+'.jsonl')).exists() for mode in modes):continue
   seed_all(7);t,m=restore(tag)
   for mode in modes:
    p=path/(mode+'.jsonl')
    if not p.exists():lines(p,run(t,m,val,mode,cache,4))
    a=list(rows(p));assert [r['id'] for r in a]==[r['id'] for r in val]
    print(tag,mode,sum(x['strict'] for x in a),sum(x['refusal'] for x in a),flush=True)
   del t,m;gc.collect();torch.cuda.empty_cache()
