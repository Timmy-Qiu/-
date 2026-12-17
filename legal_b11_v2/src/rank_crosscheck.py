"""Compare independent CPU and formal retrieval runs on identical STARD IDs."""
import csv
import json
from pack import W,digest
from unify import records


def main():
    lock=json.loads((W/'configs/final_lock.json').read_text())
    path=W/'splits/locked_test_inputs.jsonl'
    assert digest(path)==lock['input_hash']
    ids={r['id'] for r in records(path) if r['source']=='stard'}
    rows=[]
    for corpus in ('laws','laws_cases'):
        cpu=W/f'results/locked_rank_cpu_{corpus}.jsonl'
        gpu=W/f'results/retrieval_test_{corpus}.jsonl'
        if not gpu.exists():
            gpu=gpu.with_suffix('.part')
        if not cpu.exists() or not gpu.exists():
            continue
        with cpu.open() as stream:
            other=[json.loads(line) for line in stream if line.endswith('\n')]
        if len(other)<len(ids):
            continue
        ref={r['id']:r for r in other}
        assert len(other)==len(ids) and ref.keys()==ids
        with gpu.open() as stream:
            observations=[json.loads(line) for line in stream if line.endswith('\n')]
        if len(observations)<4*len(ids):
            continue
        assert len(observations)==4*len(ids)
        for method in ('bm25','dense','hybrid','rerank'):
            panel=[r for r in observations if r['method']==method]
            assert len(panel)==len(ids) and {r['id'] for r in panel}==ids
            same_order=same_set=cpu_only=gpu_only=both=0
            for r in panel:
                other=ref[r['id']]
                assert r['group_id']==other['group_id']
                a,b=other['ranked_ids'][method][:3],r['ranked_ids'][:3]
                same_order+=a==b
                same_set+=set(a)==set(b)
                x,y=other['metrics'][method]['hit@3'],r['hit@3']
                cpu_only+=x and not y
                gpu_only+=y and not x
                both+=x and y
            rows.append(dict(corpus=corpus,method=method,n=len(ids),identical_top3_order=same_order,
                             identical_top3_set=same_set,both_hit3=both,cpu_only_hit3=cpu_only,
                             gpu_only_hit3=gpu_only,both_miss3=len(ids)-both-cpu_only-gpu_only))
    if rows:
        out=W/'results/retrieval_device_agreement.csv'
        temp=out.with_suffix('.part')
        with temp.open('w') as f:
            writer=csv.DictWriter(f,fieldnames=rows[0])
            writer.writeheader()
            writer.writerows(rows)
        temp.replace(out)


if __name__=='__main__':
    main()
