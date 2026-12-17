import json
from pathlib import Path
from datetime import datetime,timezone
root=Path(__file__).resolve().parents[1]
d=root/'models/Qwen3.5-27B'
m=json.loads((root/'configs/model.json').read_text())
w=[x for x in m['files'] if x['rfilename'].endswith('.safetensors')]
exact=sum((d/x['rfilename']).stat().st_size for x in w if (d/x['rfilename']).exists())
pieces=sum(p.stat().st_size for p in d.glob('.parts-*/*') if p.name.isdigit())
total=sum(x['size'] for x in w)
print(datetime.now(timezone.utc).isoformat(timespec='seconds'), f'weights {exact/2**30:.2f} verified + {pieces/2**30:.2f} staged of {total/2**30:.2f} GiB')
for p in sorted((root/'checkpoints').glob('*/complete.json')):
    s=json.loads(p.read_text())
    print(p.parent.name,s['step'],round(s['seconds'],1),round(s['peak_gib'],2))
for p in sorted((root/'results').glob('*.*')):
    if p.suffix in ['.jsonl','.partial']:
        print(p.name,len(p.read_text().splitlines()))
