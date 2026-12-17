"""Validate empirical deliverables and write a truthful per-stage acceptance record."""
import argparse,hashlib,json,os,subprocess
from pathlib import Path
from pack import W,digest
def main():
    p=argparse.ArgumentParser();p.add_argument('--progress',action='store_true');p.add_argument('--check-original',action='store_true');args=p.parse_args()
    checks={}
    def check(k,fn):
        try:checks[k]=dict(status='DONE' if bool(fn()) else 'PENDING')
        except Exception as e:checks[k]=dict(status='FAILED',detail=type(e).__name__)
    def load(path):return json.loads((W/path).read_text())
    check('locked_base_weights',lambda:all(load(f'manifests/{s}.weights.json')['files'] for s in ['test1','test2','test3']))
    check('word_import',lambda:load('manifests/word_import.json')['failures']==0 and all(digest(W.parent/'data'/f)==h for f,h in load('manifests/word_import.json')['containers'].items()))
    check('official_cail',lambda:all(r['mirror_only']==r['official_only']==0 for r in load('manifests/cail_official_comparison.json').values()))
    check('split_hashes',lambda:(W/'manifests/freeze.json').exists() and all(digest(W/'splits'/k)==v for k,v in load('manifests/freeze.json')['files'].items()))
    check('group_leakage',lambda:(W/'manifests/leakage_audit.json').exists() and load('manifests/leakage_audit.json')['training_eval_group_intersection']==load('manifests/leakage_audit.json')['case_index_holdout_intersection']==0)
    check('historical_results',lambda:load('manifests/historical_results_integrity.json')['identical']==load('manifests/historical_results_integrity.json')['entries'])
    check('case_index_lineage',lambda:load('manifests/lineage_index_audit.json')['status']=='DONE')
    check('supervision_mask',lambda:load('manifests/sft_mask_audit.json')['accepted']==load('manifests/sft_mask_audit.json')['answer_decode_checks'] and load('manifests/sft_mask_audit.json')['identical_input_and_label_stream_both_scales'])
    for scale in ['test2','test3']:
        for stage in ['base','cpt']:
            p=f'results/ppl/{scale}/{stage}.json'
            check(p,lambda p=p:(W/p).exists() and all(v['n']>0 and v['ppl']>0 for v in load(p)['sources'].values()) and len(load(p)['sources'])==3)
    check('dashboard_browser',lambda:(W/'reports/dashboard_check.json').exists() and not load('reports/dashboard_check.json')['external_requests'] and not load('reports/dashboard_check.json')['js_errors'])
    for scale,stages in [('test2',['cpt','sft','cpt_sft','dpo','grpo','dpo_grpo','sft_grpo','disc_sft']),('test3',['cpt','sft','cpt_sft','dpo','grpo','dpo_grpo','sft_grpo','disc_sft'])]:
        for stage in stages:
            runs=list((W/'checkpoints'/scale/stage).glob('*/complete.json'));events=list((W/'checkpoints'/scale/stage).glob('*/events.jsonl'))
            def valid(run):
                end=json.loads(run.read_text());dir_=run.parent/end.get('best',end['last'])
                return digest(dir_/'adapter_model.safetensors')==(end.get('best_sha256') or end.get('sha256')) and (dir_/'training.pt').is_file()
            check(scale+'/'+stage,lambda:bool(runs) and all(map(valid,runs)))
            if not runs and events:
                live=load('logs/heartbeat.json').get('training',[]) if (W/'logs/heartbeat.json').exists() else []
                active=any(r['scale']==scale and r['stage']==stage and r['status']=='RUNNING' for r in live)
                checks[scale+'/'+stage].update(status='RUNNING' if active else 'PENDING',latest=json.loads(events[-1].read_text().splitlines()[-1]).get('step',0))
    for name in ['runlog.md','results/citation_errors.csv','results/predictions.jsonl','results/retrieval.jsonl','results/training_seed_summary.csv','manifests/rag_freeze.json','manifests/dense_laws.json','manifests/dense_laws_cases.json','results/retriever_selection.json','configs/final_lock.json','results/metrics.csv','results/paired_delta.csv','results/cost.csv','reports/human_review_status.md','reports/reproduce.md','reports/final_report_zh.md','reports/poster_summary_zh.md','reports/cleanroom.json','reports/shareable.tar.gz']:
        check(name,lambda p=W/name:p.is_file() and p.stat().st_size)
    for figure in ['01_all_sources','02_training','03_final_conditions','04_final_retrieval','05_final_paired','06_final_citation_errors','07_general_and_legal','08_final_cost','09_poster']:
        check('figure/'+figure,lambda figure=figure:all((W/f'figures/{figure}.{suffix}').is_file() for suffix in ('png','svg','pdf')) and (W/f'results/{figure}.csv').exists())
    if args.check_original:
        with (W/'logs/originals_after.log').open('w') as f:
            code=subprocess.run(['sha256sum','--check','--quiet',str(W/'manifests/original.sha256')],cwd=W.parent,stdout=f,stderr=subprocess.STDOUT).returncode
        (W/'manifests/originals_after.json').write_text(json.dumps(dict(matched=code==0,manifest=digest(W/'manifests/original.sha256'))))
    check('originals_after',lambda:(W/'manifests/originals_after.json').is_file() and load('manifests/originals_after.json')['matched'])
    status='DONE' if all(v['status']=='DONE' for v in checks.values()) else 'PENDING'
    (W/'reports/acceptance.json').write_text(json.dumps(dict(status=status,checks=checks),ensure_ascii=False,indent=2))
    if status=='DONE' and args.check_original:
        path=W/'reports/delivery.complete.json'
        tmp=path.with_suffix('.tmp')
        tmp.write_text(json.dumps(dict(status=status,acceptance_sha256=digest(W/'reports/acceptance.json'))))
        tmp.replace(path)
    if status!='DONE' and not args.progress:raise SystemExit(1)
if __name__=='__main__':main()
