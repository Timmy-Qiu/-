from state import *
def work(mode,s,seed,task):
    base=root(mode,s,int(seed))
    assert os.environ.get('B11V3_JOB') and os.environ['CUDA_VISIBLE_DEVICES'].startswith('GPU-')
    if mode=='formal':assert read(W/'configs/lock.json')['signature']==signature()
    if task in cfg['budgets']:
        from train import train
        train(base,task)
    else:
        from infer import predict
        predict(base,task)
if __name__=='__main__':work(*sys.argv[1:])
