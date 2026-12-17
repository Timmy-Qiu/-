"""Admit a second evaluation only after the first has loaded and written output."""
import json
import os
import sys
import time
from pathlib import Path

W=Path(os.environ['W'])
gpu=sys.argv[1]
if 'generate.py' != Path(sys.argv[2]).name:
    sys.exit(1)
for p in Path('/proc').glob('[0-9]*'):
    try:
        if (p/'fd/9').readlink()!=W/f'logs/card-{gpu}.lock':
            continue
        args=(p/'cmdline').read_bytes().decode().split('\0')
        if args[1]!=str(W/'src/job.py') or str(W/'src/generate.py') not in args or '--locked' not in args:
            continue
        stage=args[args.index('--stage')+1]
        scale=args[args.index('--scale')+1]
        root=W/'results/test'/scale/stage
        for f in root.glob('*/*/predictions.jsonl'):
            if (f.parent/'complete.json').exists() or time.time()-f.stat().st_mtime>180:
                continue
            with f.open() as stream:
                if sum(r.endswith('\n') for r in stream)>=50:
                    print('Concurrent evaluation on',gpu,'with',scale,stage,'job PID',p.name,flush=True)
                    sys.exit(0)
    except (OSError,ValueError,IndexError):
        continue
sys.exit(1)
