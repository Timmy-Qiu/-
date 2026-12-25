"""One physical GPU per job. Queue on the same flock as the previous round."""
from common import *
import fcntl,shutil,subprocess,contextlib
def gpu(i):
 q=subprocess.check_output(['nvidia-smi','-i',i,'--query-gpu=uuid,memory.free,utilization.gpu','--format=csv,noheader,nounits'],text=True)
 u,f,l=q.strip().split(', ')
 return u,int(f),int(l)
if __name__=='__main__':
 i,minimum,script,*args=sys.argv[1:]
 name=sha(js([script,*args]))[:16]
 log=Path('logs/slots.jsonl')
 with open('logs/'+name+'.lock','a') as job:
  fcntl.flock(job,fcntl.LOCK_EX|fcntl.LOCK_NB)
  journal(log,event='queued',pid=os.getpid(),gpu=i,script=script,args=args)
  while True:
   with contextlib.ExitStack() as stack:
    first=stack.enter_context(open('../quality_v2/logs/gpu'+i+'.lock','r'))
    fcntl.flock(first,fcntl.LOCK_EX)
    u,f,l=gpu(i)
    fds=[first]
    try:
     for typ in ['card','secondary']:
      path=V/f'logs/{typ}-{u}.lock'
      if typ=='secondary' and not path.exists():continue
      fd=stack.enter_context(path.open('r'));fds.append(fd)
      fcntl.flock(fd,fcntl.LOCK_EX|fcntl.LOCK_NB)
     u,f,l=gpu(i)
     if f>=int(minimum) and shutil.disk_usage('.').free>12*2**30:
      env=dict(os.environ,CUDA_VISIBLE_DEVICES=u,B11V3_FREE=str(f))
      start=time.monotonic()
      p=subprocess.Popen([sys.executable,'-u',script,*args],env=env,pass_fds=tuple(x.fileno() for x in fds+[job]))
      journal(log,event='start',pid=p.pid,gpu=i,uuid=u,free=f,script=script,args=args)
      while p.poll() is None:
       try:p.wait(timeout=30)
       except subprocess.TimeoutExpired:
        _,free,load=gpu(i)
        journal(log,event='monitor',pid=p.pid,gpu=i,free=free,load=load)
      journal(log,event='end',gpu=i,pid=p.pid,rc=p.returncode,wall_s=time.monotonic()-start)
      sys.exit(p.returncode)
    except BlockingIOError:pass
   time.sleep(15)
