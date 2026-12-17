from laws import W,sha
from unify import records
from prepare import prompt
from benchmarks import write
from pack import digest
import json
def main():
    rows=[r for r in records(W/'splits/source_groups.jsonl') if r['source']=='cail' and r['split']=='dev' and r['gold'].get('articles')]
    rows.sort(key=lambda r:sha('7/dpodev/'+r['id']))
    known=sorted({n for r in records(W/'splits/train_dpo.jsonl') for n in json.loads(r['chosen'])['articles']})
    result=[]
    for r in rows[:192]:
        q,chosen=prompt(r);art=r['gold']['articles'];near=min(set(known)-set(art),key=lambda v:(abs(v-art[0]),v))
        alt=dict(r['gold']);alt['articles']=sorted([near,*art[1:]])
        result.append(dict(id=r['id'],group_id=r['group_id'],split='dev',prompt=q,chosen=chosen,rejected=json.dumps(alt,ensure_ascii=False,separators=(',',':'))))
    write('preference_dev.jsonl',result)
    print(len(result),digest(W/'splits/preference_dev.jsonl'))
if __name__=='__main__':main()
