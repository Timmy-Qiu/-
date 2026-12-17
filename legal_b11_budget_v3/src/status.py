from state import *
import subprocess
def cards():
    raw=subprocess.check_output(['nvidia-smi','--query-gpu=index,uuid,memory.free,utilization.gpu,name','--format=csv,noheader,nounits'],text=True)
    return [dict(index=i,uuid=u,free=int(f),load=int(l) if l.isdigit() else 101,name=n) for i,u,f,l,n in (line.strip().split(', ') for line in raw.splitlines())]
def plan(mode,s,seed):
    if mode=='smoke':
        return ['M','E','dev-E'] if s!='0.8B' else ['M','C','P','D','E','dev-C','dev-D','dev-E','select']
    if seed!=7:return cfg['order']+['dev-'+a for a in 'CDE']+['select']+['test-'+a for a in 'CDE']
    return cfg['order']+['dev-'+a for a in 'CDE']+['select']+['test-'+a for a in 'ABMCDEF']+['ppl-'+a for a in 'APMCDE']
def done(base,task):
    return (base/'selection.json' if task=='select' else base/task/'complete.json').exists()
def refresh(active=None,gpus=None):
    if active is not None:save(W/'logs/current.json',active)
    if gpus is not None:save(W/'logs/cards.json',dict(utc=now(),cards=gpus))
    def latest(n):
        p=W/f'logs/{n}.json';return read(p) if p.exists() else {}
    info=latest('current');gpu=latest('cards');eta=0;entries=[];used=0;total=0;preds=0
    for mode in ('smoke','formal'):
        for s in (['27B','4B','0.8B'] if mode=='smoke' else list(scales)):
            b=root(mode,s,7);slow={'4B':1.,'0.8B':.75,'27B':4.}[s]
            for task in plan(mode,s,7):
                p=b/task;st='DONE' if done(b,task) else info['status'] if info.get('path')==str(p) else 'PENDING'
                n=elapsed=0;estimate=0
                if task in cfg['budgets'] and (p/'last.json').exists():
                    last=read(p/'last.json');n=last['step'];elapsed=last['used']
                if (p/'predictions.jsonl').exists():n=sum(1 for l in (p/'predictions.jsonl').open('rb') if l.endswith(b'\n'))
                if mode=='formal':
                    if task in cfg['budgets']:used+=elapsed
                    if task.startswith('test-'):preds+=n;total+=int(st=='DONE')
                if st!='DONE' and task!='select':
                    estimate=45*slow
                    if mode=='smoke':estimate+=25*slow
                    elif task in cfg['budgets']:estimate+=max(0,cfg['budgets'][task]-elapsed)*1.05
                    else:
                        size=486 if task.startswith('test-') else 64 if task.startswith('dev-') else 144
                        field='seconds' if size==144 else 'generation_seconds'
                        rate=(.18 if size==144 else 1.15 if task in ['test-B','test-F'] else .72)*slow
                        if n>=20:
                            try:rate=sum(r[field] for r in rows(p/'predictions.jsonl'))/n
                            except ValueError:pass
                        estimate+=max(0,size-n)*rate
                eta+=estimate
                entries.append(dict(mode=mode,scale=s,task=task,status=st,n=n,effective_s=elapsed,forecast_s=estimate))
    log=W/'logs/jobs.jsonl'
    jobs=list(rows(log)) if log.exists() else []
    spent=sum(j.get('wall_s',0) for j in jobs if j.get('gpu'))
    stats=dict(utc=now(),current=info,gpus=gpu,effective_s=used,gpu_wall_finished_s=spent,core_committed=total,core_written=preds,remaining_gpu_h_forecast=eta/3600,stages=entries)
    save(W/'ledger.json',stats)
    lines_=['# B11 三尺度预算研究',f"UTC {stats['utc']}  ·  {info.get('status','PENDING')}  ·  {info.get('path','')}  ·  {info.get('reason','')}",f"显存快照 {gpu.get('utc','')}  ·  "+' / '.join(f"GPU {c['index']} {c['free']:,} MiB" for c in gpu.get('cards',[])),'按规模与阶段检查可用显存（见协议），单卡共享 UUID 锁，同时仅一个新增 GPU 作业。',f'P0 有效训练累计 {used/3600:.3f} h，主预算 6.5 h。已结束 GPU 作业含演练累计 {spent/3600:.3f} h。核心预测已写 {preds}/10206，提交 {total}/21 组。','P0 已完成，剩余占卡 0 h。' if not eta else f'P0 剩余占卡估计 {eta/3600:.2f} h，排队时间未知。按历史吞吐、加载先验及各组实测速率更新，27B 暂按 4B 的四倍耗时起算。',('双模型复核完成，未进行人工评审。' if (R/'review/results.json').exists() else '未进行人工评审。')+'P1、P2 独立排期。','[账本](ledger.json) · [作业](logs/jobs.jsonl) · [协议](configs/protocol.json)','|批次|模型|任务|状态|步或条|有效秒|','|---|---|---|---|---:|---:|']
    lines_ += [f"|{r['mode']}|{r['scale']}|{r['task']}|{r['status']}|{r['n']}|{r['effective_s']:.2f}|" for r in entries]
    save(W/'STATUS.md','\n\n'.join(lines_[:8])+'\n\n'+'\n'.join(lines_[8:])+'\n')
if __name__=='__main__':refresh(gpus=cards())
