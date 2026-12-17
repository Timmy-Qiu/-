import argparse,json,yaml
from laws import W,sha
from unify import records
from pack import digest
from benchmarks import write
from variants import resolve
from train_lm import atomic_json
def main():
    parser=argparse.ArgumentParser();parser.add_argument('--preflight',action='store_true')
    args=parser.parse_args()
    matrix=W/'configs/matrix.yaml';cfg=yaml.safe_load(matrix.read_text())
    rows=list(records(W/'splits/test_inputs.jsonl'));selected=[]
    for source,limit in cfg['test_sampling'].items():
        pool=sorted([r for r in rows if r['source']==source],key=lambda r:sha('7/test/'+r['group_id']+'/'+r['id']))
        selected+=pool if limit=='all' else pool[:limit]
    proposals=[];model_hashes={};absent=[]
    for scale,stages in cfg['priority'].items():
        for stage in stages+cfg.get('optional_before_test_lock',{}).get(scale,[]):
            file=(W/f'manifests/{scale}.weights.json') if stage=='base' else None
            if not file:
                ck=resolve(scale,stage);file=ck/'adapter_model.safetensors' if ck else None
            if not file:absent.append([scale,stage]);continue
            proposals.append([scale,stage,','.join(cfg['conditions'])]);model_hashes[scale+'/'+stage]=digest(file)
    pending=[scale+'/'+stage for scale,stages in cfg['priority'].items() for stage in stages if scale+'/'+stage not in model_hashes]
    counts={source:sum(r['source']==source for r in selected) for source in cfg['test_sampling']}
    assert len({r['id'] for r in selected})==len(selected)
    if args.preflight:
        atomic_json(W/'reports/lock_preflight.json',dict(ready_main=sum(map(len,cfg['priority'].values()))-len(pending),
            pending_main=pending,ready_combinations=len(proposals),missing_combinations=absent,
            selected_input_counts=counts,conditions=cfg['conditions'],ready_prediction_count=len(selected)*len(cfg['conditions'])*len(proposals)))
        return
    for required in ('test2/dpo_grpo','test2/grpo','test3/cpt_sft','test3/sft','test1/base'):
        if required not in model_hashes:raise RuntimeError('正式优先组合等待检查点 '+required)
    assert (W/'results/retriever_selection.json').exists()
    out=W/'configs/final_lock.json'
    if out.exists():
        prev=json.loads(out.read_text());assert prev['matrix_hash']==digest(matrix) and prev['input_hash']==digest(W/'splits/locked_test_inputs.jsonl');return
    write('locked_test_inputs.jsonl',selected)
    atomic_json(out,dict(fixed_corpus_hash=digest(W.parent/"test1/data/stard/release.zip"),combinations=proposals,absent=absent,model_hashes=model_hashes,input_hash=digest(W/'splits/locked_test_inputs.jsonl'),gold_hash=digest(W/'splits/test_gold.jsonl'),matrix_hash=digest(matrix),freeze_hash=digest(W/'manifests/freeze.json'),retriever_selection_hash=digest(W/'results/retriever_selection.json'),code={n:digest(W/'src'/n) for n in ('generate.py','retrieve.py','retrieval_eval.py','dense.py','score.py','macro.py','eval_citation.py','citation_v2.py','reward.py','prepare.py','prediction_resume.py','locked_outputs.py','visible_citations.py','fixed_panel.py','fixed_generate.py')},alias_hash=digest(W/'configs/legal_aliases.json'),counts=counts))
if __name__=='__main__':main()
