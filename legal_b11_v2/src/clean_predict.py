"""Re-run identical development inputs into independent output trees and compare predictions."""
import argparse,hashlib,json,os,subprocess,tempfile
from pathlib import Path
from pack import W,digest
def main():
    p=argparse.ArgumentParser();p.add_argument('--scale',default='test2');p.add_argument('--parent',type=Path,required=True);a=p.parse_args()
    hashes=[];ids=[]
    with tempfile.TemporaryDirectory(dir=W/'tmp') as tmp:
        common=Path(tmp);(common/a.scale).symlink_to(W.parent/a.scale,target_is_directory=True)
        for i in range(2):
            clean=common/f'isolated{i}';clean.mkdir()
            for folder in ['src','splits','manifests','configs']:(clean/folder).symlink_to(W/folder,target_is_directory=True)
            for folder in ['cache','results']:(clean/folder).mkdir()
            env=dict(os.environ,W=str(clean))
            subprocess.run([os.environ['PY'],'-u',W/'src/generate.py','--scale',a.scale,'--stage','reload','--parent',a.parent,'--split','dev','--conditions','closed','--limit','3'],env=env,check=True)
            fp=next((clean/'results').rglob('predictions.jsonl'))
            predictions=[json.loads(l) for l in fp.open()]
            corpus=[(v['id'],v['prediction']) for v in predictions]
            assert len(corpus)==3
            hashes.append(hashlib.sha256(json.dumps(corpus,ensure_ascii=False).encode()).hexdigest());ids=[v['id'] for v in predictions]
    assert hashes[0]==hashes[1]
    table=json.loads((W/'reports/cleanroom_aggregation.json').read_text())
    assert all(table['same_table_hashes'].values())
    (W/'reports/cleanroom.json').write_text(json.dumps(dict(sample_ids=ids,same_prediction_hash=hashes[0],adapter_sha256=digest(a.parent/'adapter_model.safetensors'),aggregation=table),indent=2,ensure_ascii=False))
if __name__=='__main__':main()
