"""Keep official boundaries, collapse related facts, and assign disjoint task pools."""
from laws import W,norm,signature,shingles,sha
import collections, json,re
import numpy as np
import pyarrow.parquet as pq
def redact(text,names=()):
    for i,name in enumerate(sorted(set(filter(None,names)),key=lambda x:(-len(x),x))):
        text=text.replace(name,f'当事人{i+1}')
    for pat,replacement in [(r'(?<!\d)\d{17}[\dXx](?!\d)','[证件]'),(r'(?<!\d)1[3-9]\d{9}(?!\d)','[电话]'),(r'(?<!\d)\d{15,19}(?!\d)','[号码]'),(r'(?:住址|家庭住址|现住址|户籍地址|住所地)[：:]?[^，。；\n]{3,90}','[地址]')]:
        text=re.sub(pat,replacement,text)
    return text
def main():
    rows=[]; texts=[]; parent=[]; seen={}; buckets=collections.defaultdict(list); stats=collections.Counter()
    def root(i):
        while parent[i]!=i: parent[i]=parent[parent[i]]; i=parent[i]
        return i
    def union(i,j):
        a,b=sorted([root(i),root(j)]); parent[b]=a
    for split in ['test','valid','train']:
        file=next((W/'raw/cail/data').glob(f'*_{split}-*.parquet'))
        for batch in pq.ParquetFile(file).iter_batches(batch_size=256):
            for row in batch.to_pylist():
                stats['input_'+split]+=1
                fact=redact(row.pop('fact'),row.pop('criminals') or []); txt=norm(re.sub(r'^.{0,45}?(?:指控|审理查明|公诉机关指控)[：:，,]?','',fact))
                if len(txt)<30: stats['short_'+split]+=1; continue
                key=sha(txt)
                if key in seen: stats['exact_removed_'+split]+=1; continue
                i=len(rows); parent.append(i);seen[key]=i
                h=shingles(txt); bands=signature(h)
                candidates={j for b,s in enumerate(bands) for j in buckets[b,s]}
                for j in candidates:
                    if root(i)==root(j): continue
                    g=shingles(texts[j]); inter=len(np.intersect1d(h,g,assume_unique=True))
                    if inter/(len(g)+len(h)-inter)>=.85 or (min(len(h),len(g))>=128 and inter/min(len(h),len(g))>=.95):union(i,j)
                for b,s in enumerate(bands):buckets[b,s].append(i)
                texts.append(txt)
                art=sorted(set(row['relevant_articles'] or [])); charges=sorted({s.strip('[]') for s in row['accusation'] or []})
                months=row['imprisonment'];penalty=({'type':'死刑'} if row['death_penalty'] else {'type':'无期徒刑'} if row['life_imprisonment'] else {'type':'有期徒刑','months':int(months)} if months and months>0 and months.is_integer() else None)
                gold={k:v for k,v in [('articles',art),('charges',charges),('penalty',penalty)] if v}
                rows.append(dict(id='cail-'+key,source='cail',source_id=f'{split}-{stats["input_"+split]}',official_split=split,text=fact,gold=gold,sha256=sha(fact),version='b215fb785407b96bee3a1d157e5ea5ea659f0d72',parent_ids=[]))
        print(split,stats['input_'+split],flush=True)
    reps=[i for i in range(len(rows)) if root(i)==i]
    order=sorted((i for i in reps if rows[i]['official_split']=='train'),key=lambda i:sha('7|'+rows[i]['id']))
    # Fallback facts drawn once before allocating supervision.
    cpt=set(order[:20000]); train=order[20000:]; a=int(.8*len(train));b=int(.9*len(train))
    tasks={i:'cpt' for i in cpt}
    for i,idx in enumerate(train):tasks[idx]='sft' if i<a else 'dpo' if i<b else 'grpo'
    out=W/'processed/cail.jsonl.part'
    with out.open('w') as f:
        for i in reps:
            row=rows[i];s=row['official_split']
            row.update(group_id=row['id'],split='dev' if s=='valid' else s,task=tasks.get(i,'eval'))
            stats[row['split']+'_'+row['task']]+=1
            f.write(json.dumps(row,ensure_ascii=False)+'\n')
    out.replace(out.with_suffix(''));stats['near_removed']=len(rows)-len(reps)
    (W/'manifests/cail_split.json').write_text(json.dumps(stats,indent=2))
if __name__=='__main__':main()
