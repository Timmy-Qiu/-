"""Run the independent full-corpus CPT branch through the validated LM training entry point."""
import argparse,json,os,subprocess
from pathlib import Path
import numpy as np
from pack import W,digest
def main():
    a=argparse.ArgumentParser();a.add_argument('--scale',required=True);a.add_argument('--prepare-only',action='store_true');args=a.parse_args()
    common=W/'branches';branch=common/'cpt_full';branch.mkdir(parents=True,exist_ok=True)
    links={common/args.scale:W.parent/args.scale,branch/'src':W/'src',branch/'configs':W/'configs',branch/'manifests':W/'manifests'}
    for dest,src in links.items():
        if not dest.exists():dest.symlink_to(src,target_is_directory=True)
        assert dest.resolve()==src.resolve()
    models=next((W.parent/args.scale/'models').glob('Qwen*'))
    full=W/'processed/test2/full_cpt';info=json.loads((full/'freeze.json').read_text());assert info['tokenizer']==digest(models/'tokenizer.json')
    assert info['sha256']==digest(full/'tokens.u32')
    out=branch/'processed'/args.scale;out.mkdir(parents=True,exist_ok=True)
    array=out/'cpt_train.npy';dev=out/'cpt_dev.npy';meta_path=out/'cpt_freeze.json'
    if meta_path.exists():
        old=json.loads(meta_path.read_text())
        assert old['parent_sha256']==digest(full/'freeze.json') and old['train']['sha256']==digest(array) and old['dev']['sha256']==digest(dev)
    else:
        original=np.memmap(full/'tokens.u32',dtype='<u4',mode='r')
        tmp=array.with_suffix('.part');arr=np.lib.format.open_memmap(tmp,mode='w+',dtype='int32',shape=original.shape)
        for i in range(0,len(arr),1024*1024):arr[i:i+1024*1024]=original[i:i+1024*1024]
        arr.flush();del arr;tmp.replace(array)
        if not dev.exists():dev.symlink_to(W/'processed'/args.scale/'cpt_dev.npy')
        meta_path.write_text(json.dumps(dict(scope='全量合格法规及独立 5 万案情片段 CPT',parent_sha256=digest(full/'freeze.json'),train=dict(sha256=digest(array),tokens=len(original)),dev=dict(sha256=digest(dev))),ensure_ascii=False,indent=2))
    if not args.prepare_only:
        env=dict(os.environ,W=str(branch))
        subprocess.run([os.environ['PY'],'-u',W/'src/train_lm.py','--scale',args.scale,'--stage','cpt','--seed','7','--recipe','full'],env=env,check=True)
if __name__=='__main__':main()
