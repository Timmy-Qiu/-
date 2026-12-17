"""Read selected-retriever dev panels whose generation identity matches the frozen inputs."""
import json

from laws import sha
from pack import W, digest
from prepare import SYS
from unify import records
from variants import resolve


def panels():
    inputs=W/'splits/stard_development.jsonl'
    items={r['id']:r for r in records(inputs) if r['split']=='dev'}
    input_hash=digest(inputs)
    selected=json.loads((W/'results/retriever_selection.json').read_text())
    generator_hash=digest(W/'src/generate.py')
    indexes={'closed':'closed'}
    for condition,manifest in [('laws','bm25_archive'),('laws_cases','bm25_all_cases')]:
        indexes[condition]=json.loads((W/f'manifests/{manifest}.json').read_text())['index_sha256']
    base=W/'results/dev'
    models={}
    for end in sorted(base.glob('*/*/*/*/complete.json')):
        scale,stage,condition=end.relative_to(base).parts[:3]
        receipt=json.loads(end.read_text())
        if receipt['n']!=len(items):
            continue
        if (scale,stage) not in models:
            path=W/f'manifests/{scale}.weights.json'
            if stage!='base':
                adapter=resolve(scale,stage)
                if not adapter:
                    continue
                path=adapter/'adapter_model.safetensors'
            models[scale,stage]=digest(path)
        model=models[scale,stage]
        key=sha(json.dumps([input_hash,list(items),model,indexes[condition],generator_hash,SYS,'dev',stage,selected]))
        if end.parent.name!=key[:16]:
            continue
        output=end.parent/'predictions.jsonl'
        assert receipt['run_id']==key and digest(output)==receipt['sha256']
        rows=list(records(output))
        assert len(rows)==len(items) and {r['id'] for r in rows}==items.keys()
        for row in rows:
            assert (row['scale'],row['stage'],row['condition'])==(scale,stage,condition)
            assert row['group_id']==items[row['id']]['group_id']
            assert row['model_hash']==model and row['index_hash']==indexes[condition]
        yield scale,stage,condition,receipt,rows
