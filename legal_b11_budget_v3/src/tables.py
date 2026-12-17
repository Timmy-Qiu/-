from common import *
import io
T=R/'tables'
def export(name,rr,fields=()):
    rr=list(rr);keys=list(dict.fromkeys([*fields,*(k for r in rr for k in r)]))
    if not keys:return
    out=io.StringIO();w=csv.DictWriter(out,keys);w.writeheader();w.writerows(rr)
    save(T/(name+'.csv'),out.getvalue())
def records(name):
    with (T/(name+'.csv')).open() as f:return list(csv.DictReader(f))
