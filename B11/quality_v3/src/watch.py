from common import *
import torch,fcntl
lock=open('logs/snapshot.lock','a');fcntl.flock(lock,fcntl.LOCK_EX|fcntl.LOCK_NB)
seen={}
while True:
 for cfg in Path('checkpoints').glob('*_r*/config.json'):
  d=cfg.parent;src=d/'last.pt';dest=d/'epoch1.pt'
  if dest.exists() or not src.exists():continue
  inode=src.stat().st_mtime_ns
  if inode==seen.get(d):continue
  seen[d]=inode
  o=torch.load(src,mmap=True,map_location='cpu',weights_only=True)
  st=o['state']
  if st['q']==4 and st['cursor']==0 or st['q']==3 and st['step']==(sum(1 for _ in rows(d/'order0.jsonl'))+15)//16:
   assert o['identity']==read(cfg)['identity']
   o['opt']=None
   torch.save(o,d/'epoch1.tmp');(d/'epoch1.tmp').replace(dest)
   journal(Path('logs/snapshots.jsonl'),name=d.name,sha256=digest(dest),step=st['step'])
  elif st['q']>4:print('missing',d,flush=True)
 time.sleep(4)
