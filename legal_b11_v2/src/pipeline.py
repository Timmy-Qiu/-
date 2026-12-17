"""Sequential entry point with content-addressed receipts for verified CPU stages."""
import argparse,fcntl,hashlib,json,os,subprocess,sys,time
from pathlib import Path
from pack import W,digest
from receipts import STAGES,valid,commit
def main():
    steps=['audit','fetch','normalize','split','prepare','index','cpt','series','retrieval-dev','lock','retrieval-test','evaluate','score','report','verify']
    a=argparse.ArgumentParser();a.add_argument('--resume',action='store_true');a.add_argument('--from',dest='start',choices=steps);a.add_argument('--only',choices=steps);a.add_argument('--dry-run',action='store_true');a.add_argument('--scale',choices=['test1','test2','test3'],default='test2');a.add_argument('--seed',type=int,default=7)
    args=a.parse_args();selected=[args.only] if args.only else steps[steps.index(args.start) if args.start else 0:]
    if args.dry_run:print(json.dumps(dict(stages=selected,scale=args.scale,seed=args.seed)));return
    name=f'{args.scale}-{args.seed}';lock=(W/'logs'/f'pipeline-{name}.lock').open('w')
    try:fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
    except BlockingIOError:raise SystemExit('同一尺度和种子的流水线已经运行')
    def run(file,opts=(),gpu=False):
        cmd=[sys.executable,'-u',str(W/'src'/file),*map(str,opts)]
        with (W/'logs'/f'pipeline-{name}-{stage}.log').open('a') as f:
            subprocess.run(([str(W/'src/gpu.sh')] if gpu else [])+cmd,stdout=f,stderr=subprocess.STDOUT,check=True)
    for stage in selected:
        if args.resume and stage in STAGES and valid(stage,args.scale):
            print(stage,"verified",flush=True);continue
        print(stage,flush=True)
        if stage=='audit':run('audit.py')
        elif stage=='fetch':
            run('fetch.py');run('fetch_encoder.py');run('fetch_cail_official.py');run('reconcile_cail.py');run('provenance.py')
        elif stage=='normalize':run('laws.py');run('word_import.py');run('word_history.py');run('alias_map.py');run('cail.py');run('other_sources.py',['other']);run('other_sources.py',['cases'])
        elif stage=='split':run('benchmarks.py');run('unify.py')
        elif stage=='prepare':run('prepare.py');run('rag_manifest.py');run('candidates.py');run('dev_preferences.py');run('pack.py',['--scale',args.scale]);run('encode_sft.py',['--scale',args.scale])
        elif stage=='index':
            for index,meta,source in [('index','bm25','processed/laws_index.jsonl'),('word','bm25_word','processed/word_index_supplement.jsonl'),('cases','bm25_cases','splits/rag_cases.jsonl'),('archive','bm25_archive','processed/word_historical_supplement.jsonl'),('all_cases','bm25_all_cases','splits/rag_cases.jsonl')]:
                manifest=W/f'manifests/{meta}.json';path=W/'indexes'/dict(index='laws_bm25.sqlite',word='laws_word_bm25.sqlite',cases='laws_cases_bm25.sqlite',archive='laws_all_bm25.sqlite',all_cases='laws_all_cases_bm25.sqlite')[index]
                if args.resume and manifest.exists() and path.exists():
                    info=json.loads(manifest.read_text())
                    if info['input_sha256']==digest(W/source) and info['index_sha256']==digest(path):continue
                run('retrieve.py',[index])
        elif stage=='cpt':
            run('train_lm.py',['--stage','cpt','--scale',args.scale,'--seed',args.seed],True)
        elif stage=='series':run('series.py',['--scale',args.scale,'--seed',args.seed])
        elif stage in ('retrieval-dev','retrieval-test'):
            split=stage.split('-')[1]
            for corpus in ['laws','laws_cases']:
                if split=='dev':run('dense.py',['--corpus',corpus],True)
                run('retrieval_eval.py',['--split',split,'--corpus',corpus],True)
        elif stage=='lock':run('lock.py');run('fixed_panel.py',['--split','test'])
        elif stage=='evaluate':
            for corpus in ('laws','laws_cases'):
                run('check_rank_cache.py',['--corpus',corpus,'--require-complete'])
            matrix=json.loads((W/'configs/final_lock.json').read_text())
            if not (W/'splits/fixed_control_test/manifest.json').exists():run('fixed_panel.py',['--split','test'])
            for scale,kind,conditions in matrix['combinations']:
                if scale!=args.scale:continue
                run('fixed_series.py',['--scale',scale,'--stage',kind])
                run('locked_series.py',['--scale',scale,'--stage',kind])
        elif stage=='score':run('score.py');run('locked_outputs.py');run('blind_review.py')
        elif stage=='report':run('token_breakdown.py');run('dev_panel_score.py');run('dev_latency.py');run('dev_evidence.py');run('stage_report.py');run('dev_seed_nll.py');run('preference_lengths.py');run('alignment_summary.py');run('ppl_delta.py');run('training_cost.py');run('summarize_progress.py');run('dev_report.py');run('figures.py');run('report.py');run('check_ui.py')
        elif stage=='verify':
            run('verify_delivery.py')
        if stage in STAGES:commit(stage,args.scale)
if __name__=='__main__':main()
