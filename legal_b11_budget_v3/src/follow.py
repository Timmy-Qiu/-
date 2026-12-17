"""Wait on a milestone with early exits on queue errors or missing heartbeats."""
from common import *
import subprocess
def state():
    st=read(W/'logs/current.json');p=Path(st.get('path','/'));n=used=0
    if (p/'last.json').exists():
        v=read(p/'last.json');n=v['step'];used=round(v['used'])
    if (p/'predictions.jsonl').exists():
        with (p/'predictions.jsonl').open('rb') as f:n=sum(l.endswith(b'\n') for l in f)
    age=time.time()-(W/'ledger.json').stat().st_mtime
    return st,'/'.join(p.parts[-3:]),n,used,age
if __name__=='__main__':
    limit=time.monotonic()+float(sys.argv[1]);goal=sys.argv[2] if len(sys.argv)>2 else ''
    last=None
    while True:
        r,path,n,used,age=state();finish=time.monotonic()>=limit or (goal and goal in path)
        alive=subprocess.run(['tmux','has-session','-t',os.environ.get('B11_TMUX','b11v3_p1')],capture_output=True).returncode==0
        error=r['status']=='FAILED' or age>210 or not alive
        if last!=path or finish or error:print(now()[:19],path,r['status'],n,used,round(age),alive,flush=True)
        if finish or error or r.get('reason','').startswith('扩展队列结束'):break
        last=path;time.sleep(25)
