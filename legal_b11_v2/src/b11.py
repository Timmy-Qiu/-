import argparse,os,subprocess,sys
from pathlib import Path
W=Path(__file__).resolve().parents[1]
def main():
    a=argparse.ArgumentParser();a.add_argument('--config',required=True,type=Path);a.add_argument('command',choices=['audit','fetch','word','normalize','split','prepare','cpt-pack','index','smoke','train','evaluate','series','plot','test','retrieve-eval','lock','score','bootstrap','report','verify','freeze']);args,extra=a.parse_known_args();assert args.config.resolve()==W/'configs/main.yaml' and args.config.exists()
    def run(file,opts=(),gpu=False):
        cmd=[sys.executable,'-u',str(W/'src'/file),*opts]
        subprocess.run(([str(W/'src/gpu.sh')] if gpu else [])+cmd,check=True)
    c=args.command
    if c in ('evaluate','retrieve-eval','lock','score','bootstrap','report','verify','freeze','plot'):
        from cli_eval import dispatch
        return dispatch(c,extra,run)
    if c=='audit':run('audit.py')
    elif c=='fetch':run('fetch.py',[e for e in extra if e!='--missing-only'])
    elif c=='word':run('word_import.py')
    elif c=='normalize':
        for f in ['laws.py','word_import.py','word_history.py','alias_map.py','cail.py']:run(f)
        for source in ['other','cases']:run('other_sources.py',[source])
    elif c=='split':run('benchmarks.py');run('unify.py')
    elif c=='prepare':
        for f in ['prepare.py','rag_manifest.py','candidates.py','dev_preferences.py']:run(f)
    elif c=='cpt-pack':run('pack.py',extra)
    elif c=='index':
        p=argparse.ArgumentParser();p.add_argument('--corpus',choices=['laws','laws_cases'],required=True);p.add_argument('--methods',default='bm25,dense,hybrid,rerank');o=p.parse_args(extra)
        for s in (['index','word','archive'] if o.corpus=='laws' else ['cases','all_cases']):run('retrieve.py',[s])
        if 'dense' in o.methods:run('dense.py',['--corpus',o.corpus],True)
    elif c in ('train','smoke'):
        from cli_train import train
        train(c,extra,run)
    elif c=='series':run('series.py',extra)
    elif c=='test':subprocess.run([sys.executable,'-m','unittest','discover','-s',str(W/'tests'),'-v'],env=dict(os.environ,PYTHONPATH=str(W/'src')),check=True)
if __name__=='__main__':main()
