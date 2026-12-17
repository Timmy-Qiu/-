"""Resolve completed parents and run one experimental branch at a time."""
import argparse,json,os,subprocess,time
from pathlib import Path
import yaml
from pack import W,digest
def alignment_script(scale,stage):
    return 'align_microbatch.py' if scale=='test3' and stage in ('grpo','sft_grpo','dpo_grpo') else 'align.py'
def checkpoint(scale,stage,seed,recipe=None):
    if recipe is None and stage in ('sft','cpt_sft'):recipe='mix20k'
    candidates=[]
    for end in (W/'checkpoints'/scale/stage).glob('*/complete.json'):
        identity=json.loads((end.parent/'parent.json').read_text());result=json.loads(end.read_text())
        if identity.get('smoke') or identity['scale']!=scale or identity['stage']!=stage:continue
        if identity['seed']!=seed or recipe and identity.get('recipe')!=recipe:continue
        if stage in ('sft','cpt_sft','cpt','disc_sft'):
            src=W/'processed'/scale/('cpt_freeze.json' if stage=='cpt' else f'{identity["recipe"]}_freeze.json')
            if identity['config']!=yaml.safe_load((W/'configs/main.yaml').read_text()):continue
            if stage!='cpt_sft' and identity['parent']!=digest(W/f'manifests/{scale}.weights.json'):continue
            if identity['freeze']!=digest(src) or identity['code']!=digest(W/'src/train_lm.py'):continue
        else:
            data=W/'splits'/('dpo2k_with_cases.jsonl' if stage=='dpo' else 'train_grpo.jsonl')
            if identity.get('data')!=digest(data) or identity.get('code')!=digest(W/'src'/alignment_script(scale,stage)) or identity.get('reward_code')!=digest(W/'src/reward.py'):continue
            if stage=='dpo' and identity.get('dev_hash')!=digest(W/'splits/preference_dev.jsonl'):continue
            if identity.get('alias_hash')!=digest(W/'configs/legal_aliases.json') or identity.get('citation_code')!=digest(W/'src/citation_v2.py'):continue
        pstage={'cpt_sft':'cpt','dpo':'cpt_sft','grpo':'cpt_sft','dpo_grpo':'dpo','sft_grpo':'sft'}.get(stage)
        if pstage:
            parent=checkpoint(scale,pstage,seed)
            if not parent or digest(parent/'adapter_model.safetensors')!=identity.get('parent_hash',identity.get('parent')):continue
        path=end.parent/result.get('best',result['last'])
        assert digest(path/'adapter_model.safetensors')==(result.get('best_sha256') or result['sha256'])
        candidates.append(path)
    if len(candidates)>1:raise ValueError(f'ambiguous {stage} parent')
    return candidates[0] if candidates else None
def main():
    a=argparse.ArgumentParser();a.add_argument('--scale',required=True);a.add_argument('--seed',type=int,default=7);a.add_argument('--stages',default='sft,cpt_sft,dpo,grpo,dpo_grpo,sft_grpo,disc500,disc2k');args=a.parse_args()
    for stage in args.stages.split(','):
        recipe='mix20k';key=stage
        if stage in ('disc500','disc2k'):recipe=stage;key='disc_sft'
        completed=checkpoint(args.scale,key,args.seed,recipe if key=='disc_sft' else None)
        if completed:
            print(f'已核验 {args.scale}/{stage} seed={args.seed} {completed}',flush=True)
            continue
        src=W/'processed'/args.scale/f'{recipe}_freeze.json'
        while not src.exists():time.sleep(20)
        script='train_lm.py' if key in ['cpt','cpt_sft','sft','disc_sft'] else alignment_script(args.scale,key)
        parentstage={'cpt_sft':'cpt','dpo':'cpt_sft','grpo':'cpt_sft','dpo_grpo':'dpo','sft_grpo':'sft'}.get(key)
        cmd=[str(W/'src/gpu.sh'),os.environ['PY'],'-u',str(W/'src'/script),'--scale',args.scale,'--stage',key,'--seed',str(args.seed)]
        if parentstage:
            while not (parent:=checkpoint(args.scale,parentstage,args.seed)):time.sleep(20)
            cmd+=['--parent',str(parent)]
        if script=='train_lm.py':cmd+=['--recipe',recipe]
        for mode in ('smoke','formal'):
            if mode=='formal' and checkpoint(args.scale,key,args.seed,recipe if key=='disc_sft' else None):continue
            log=W/f'logs/{args.scale}-{stage}-{args.seed}-{mode}.log'
            with log.open('a') as f:subprocess.run(cmd+(['--smoke'] if mode=='smoke' else []),stdout=f,stderr=subprocess.STDOUT,check=True)
if __name__=='__main__':main()
