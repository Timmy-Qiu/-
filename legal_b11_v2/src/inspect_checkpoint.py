"""Read-only validation of saved state, schedule/cursor, optimizer moments and adapter weights."""
from pathlib import Path
import argparse,hashlib,json,os
import torch
from safetensors import safe_open
from pack import W,digest
def main():
    a=argparse.ArgumentParser();a.add_argument('directory',type=Path);args=a.parse_args();p=args.directory
    st=torch.load(p/'training.pt',map_location='cpu',weights_only=False)
    step=st['step'];opt=st['optimizer']['state'];assert opt
    for v in opt.values():
        assert int(v['step'])==step
        assert torch.isfinite(v['exp_avg']).all() and torch.isfinite(v['exp_avg_sq']).all()
    assert st['scheduler']['last_epoch']==step and st['cpu_rng'].numel() and st['gpu_rng'].numel()
    weights=p/'adapter_model.safetensors'
    with safe_open(str(weights),framework='pt',device='cpu') as f:
        keys=list(f.keys());assert keys and all('lora_' in k and 'visual' not in k for k in keys)
        for k in keys:assert torch.isfinite(f.get_tensor(k)).all()
    cursor={}
    identity=json.loads((p.parent/'parent.json').read_text())
    if identity['stage']=='cpt' and not identity['smoke']:
        import numpy as np
        workspace=p.resolve().parents[4]
        root=workspace/'processed'/identity['scale']
        freeze=root/'cpt_freeze.json'
        assert digest(freeze)==identity['freeze']
        metadata=json.loads(freeze.read_text())
        for split in ('train','dev'):
            assert digest(root/f'cpt_{split}.npy')==metadata[split]['sha256']
        stream=np.load(root/'cpt_train.npy',mmap_mode='r')
        length=identity['config']['sequence_length']
        accumulation=identity['config']['gradient_accumulation']
        blocks=range(0,len(stream)-1,length)
        assert 0<step<=(len(blocks)+accumulation-1)//accumulation
        consumed=min(step*accumulation,len(blocks))
        targets=sum(int(np.count_nonzero(stream[i+1:i+length]!=-100)) for i in blocks[:consumed])
        assert targets==st['count']
        offset=min(consumed*length,len(stream))
        following=stream[offset:offset+length]
        cursor=dict(consumed_rows=consumed,verified_targets=targets,next_token_offset=offset,
                    next_row_sha256=hashlib.sha256(following.tobytes()).hexdigest() if len(following)>1 else None)
    if identity['stage'] in ('sft','cpt_sft','disc_sft') and not identity['smoke']:
        root=W/'processed'/identity['scale'];recipe=identity['recipe']
        freeze=root/f'{recipe}_freeze.json';train=root/f'{recipe}_train.jsonl'
        assert digest(freeze)==identity['freeze']
        assert digest(train)==json.loads(freeze.read_text())['train']['sha256']
        limit=step*identity['config']['gradient_accumulation']
        from itertools import islice
        consumed=targets=0
        with train.open() as f:
            for line in islice(f,limit):
                consumed+=1
                targets+=sum(v!=-100 for v in json.loads(line)['labels'][1:])
            next_line=next(f,None)
        assert targets==st['count']
        cursor=dict(consumed_rows=consumed,verified_targets=targets,
                    next_row_sha256=hashlib.sha256(next_line.encode()).hexdigest() if next_line else None)
    out=W/f'manifests/ckpt_{p.parent.name}_{p.name}.json'
    out.write_text(json.dumps(dict(path=str(p),step=step,adapter_hash=digest(weights),state_hash=digest(p/'training.pt'),optimizer_parameter_groups=len(opt),tensor_count=len(keys),has_python_numpy_rng=all(k in st for k in ['python_rng','numpy_rng']),has_cuda_rng=True,**cursor),indent=2))
if __name__=='__main__':main()
