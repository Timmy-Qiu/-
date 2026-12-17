"""Read-only monitor. Exit at a stage change, failure, stale heartbeat or deadline."""
from common import *
def report():
    ledger=read(W/'ledger.json');r=ledger['current']
    loc=Path(r.get('path','/'))
    phase='/'.join(loc.parts[-4:])
    state=r.get('status')
    print(now(),state,phase,'GPU',str(r.get('gpu',''))[:12],'active_s',round(ledger['effective_s'],1),'core',ledger['core_written'],'remaining_h_est',round(ledger['remaining_gpu_h_forecast'],2))
    if (loc/'attempts.jsonl').exists():print((loc/'attempts.jsonl').read_text().splitlines()[-1][:270])
    if (loc/'predictions.jsonl').exists():print('predictions',sum(1 for _ in (loc/'predictions.jsonl').open()))
    if 'log' in r:print(Path(r['log']).read_text()[-200:])
    if state=='FAILED':print(r)
    return r.get('job'),state
if __name__=='__main__':
    job,st=report();limit=time.monotonic()+(float(sys.argv[1]) if len(sys.argv)>1 else 0)
    while time.monotonic()<limit and st in ['RUNNING','BLOCKED','PENDING']:
        time.sleep(min(10,max(0,limit-time.monotonic())))
        r=read(W/'logs/current.json')
        if (r.get('job'),r.get('status'))!=(job,st) or time.time()-(W/'ledger.json').stat().st_mtime>170:break
    if len(sys.argv)>1:report()
