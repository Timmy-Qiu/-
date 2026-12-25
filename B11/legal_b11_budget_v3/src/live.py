"""Read committed checkpoint counters without importing torch or touching CUDA."""
from common import *
import zipfile,pickle,io,fcntl
class Ignored:
    def __init__(self,*args,**kwargs):pass
    def __setstate__(self,state):pass
class Summary(pickle.Unpickler):
    def persistent_load(self,pid):return None
    def find_class(self,module,name):
        if (module,name)==('collections','OrderedDict'):return collections.OrderedDict
        return Ignored
def read_state(path):
    with zipfile.ZipFile(path) as z:
        n,=[n for n in z.namelist() if n.endswith('/data.pkl')]
        return Summary(io.BytesIO(z.read(n))).load()['scheduler']
def refresh():
    snapshots=[]
    for pointer in (W/'formal').glob('*/*/*/last.json'):
        p=pointer.parent;scale,seed,a=p.parts[-3:]
        if (p/'complete.json').exists():events=list(rows(p/'events.jsonl'))
        else:
            z=read(pointer);events=read_state(p/z['dir']/'training.pt')['events']
            assert events[-1]['step']==z['step']
        val={k:sum(r[k] for r in events) for k in ['inputs','targets','generated','seconds']}
        used=[i for r in events for i in r['ids']]
        snapshots.append(dict(scale=scale,seed=seed,stage=a,status='DONE' if (p/'complete.json').exists() else 'CHECKPOINT',steps=len(events),samples=len(used),repeats=len(used)-len(set(used)),peak_mib=max(r['peak_mib'] for r in events),**val))
    save(W/'logs/committed.json',dict(utc=now(),stages=snapshots))
    return snapshots
if __name__=='__main__':
    if len(sys.argv)==1:print(js(refresh()))
    else:
        with (W/'logs/live.lock').open('a') as f:
            fcntl.flock(f,fcntl.LOCK_EX|fcntl.LOCK_NB)
            while True:
                try:
                    result=refresh()
                    if result:journal(W/'logs/progress.jsonl',last_commits=result)
                except FileNotFoundError:pass
                if (W/'logs/extension_state.json').exists() and read(W/'logs/extension_state.json')==dict(priority='P2',status='DONE'):break
                if time.time()-(W/'ledger.json').stat().st_mtime>1800:break
                time.sleep(120)
