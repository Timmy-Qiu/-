import collections,json,hashlib
from laws import W,sha
import pyarrow.parquet as pq
def key(fact,m):
    v=[fact,sorted(m['relevant_articles']),sorted(m['accusation']),float(m['punish_of_money']),sorted(m['criminals']),bool(m['death_penalty']),bool(m['life_imprisonment']),float(m['imprisonment'])]
    return sha(json.dumps(v,ensure_ascii=False))
def main():
    report={}
    for split in ['train','valid','test']:
        src=W/f'raw/cail_official/data_{split}.json'
        a=collections.Counter();b=collections.Counter()
        for line in src.open():
            row=json.loads(line);m=row['meta'];a[key(row['fact'],dict(**m,**m['term_of_imprisonment']))]+=1
        path=next((W/'raw/cail/data').glob(f'*_{split}-*.parquet'))
        for batch in pq.ParquetFile(path).iter_batches(batch_size=512):
            for r in batch.to_pylist():b[key(r['fact'],r)]+=1
        with src.open('rb') as f: digest=hashlib.file_digest(f,'sha256').hexdigest()
        report[split]=dict(official=sum(a.values()),mirror=sum(b.values()),official_only=sum((a-b).values()),mirror_only=sum((b-a).values()),official_sha256=digest)
    (W/'manifests/cail_official_comparison.json').write_text(json.dumps(report,indent=2))
    assert all(v['official_only']==v['mirror_only']==0 for v in report.values()),'see field-level comparison before freeze'
if __name__=='__main__':main()
