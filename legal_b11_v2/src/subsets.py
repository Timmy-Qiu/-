from pack import W,digest
import json
def main():
    for scale in ['test2','test3']:
        root=W/'processed'/scale
        parent=json.loads((root/'mix20k_freeze.json').read_text())
        for n in (500,2000):
            recipe=f'mix{n if n==500 else "2k"}';meta={}
            for split in ('train','dev'):
                src=root/f'mix20k_{split}.jsonl';dest=root/f'{recipe}_{split}.jsonl'
                assert digest(src)==parent[split]['sha256']
                total=0;targets=0
                with src.open() as f,dest.open('w') as out:
                    for l in f:
                        r=json.loads(l);out.write(l);total+=1;targets+=sum(x!=-100 for x in r['labels'])
                        if split=='train' and total==n:break
                meta[split]=dict(sha256=digest(dest),parent_file_sha256=digest(src),accepted=total,effective_targets=targets)
            (root/f'{recipe}_freeze.json').write_text(json.dumps(meta,indent=2))
if __name__=='__main__':main()
