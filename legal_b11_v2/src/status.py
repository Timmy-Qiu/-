"""Write atomic progress snapshots from the actual checkpoint journal and worker state."""
import collections,datetime,hashlib,json,os,subprocess,time
from pathlib import Path
W=Path(os.environ['W'])
def j(p):
    try:return json.loads(p.read_text())
    except (FileNotFoundError,ValueError):return {}
def last(path):
    try:
        with path.open('rb') as f:
            f.seek(max(0,path.stat().st_size-25000));lines=f.read().splitlines()
        for l in reversed(lines):
            try:return json.loads(l)
            except ValueError:continue
    except OSError:pass
    return {}
def main():
    sessions=subprocess.run(['tmux','list-sessions','-F','#{session_name}'],capture_output=True,text=True).stdout.splitlines()
    now=datetime.datetime.now(datetime.UTC).isoformat(timespec='seconds');rows=[]
    for scale in ['test2','test3','test1']:
        for stage in ['cpt','sft','cpt_sft','dpo','grpo','dpo_grpo','sft_grpo','disc_sft']:
            for directory in (W/'checkpoints'/scale/stage).glob('*'):
                parent=j(directory/'parent.json');end=j(directory/'complete.json');event=last(directory/'events.jsonl')
                steps=None
                if (directory/'events.jsonl').exists():
                    with (directory/'events.jsonl').open() as f:
                        try:steps=json.loads(next(f)).get('steps')
                        except (ValueError,StopIteration):pass
                rows.append(dict(scale=scale,stage=stage,recipe=parent.get('recipe','') if stage in ('sft','disc_sft','cpt_sft') else '',seed=parent.get('seed'),status='DONE' if end else 'RUNNING' if time.time()-max((p.stat().st_mtime for p in directory.iterdir()),default=0)<900 else 'PENDING',step=event.get('step'),total=steps,token_targets=event.get('tokens'),run=str(directory.relative_to(W))))
    workers=set()
    retrieval_workers=set()
    full_workers=set()
    for proc in Path('/proc').glob('[0-9]*/cmdline'):
        try:args=proc.read_bytes().decode().split('\0')
        except (OSError,UnicodeError):continue
        if len(args)<3 or not os.path.basename(args[0]).startswith('python'):continue
        if str(W/'src/retrieval_eval.py') in args[1:3] and '--corpus' in args and '--split' in args and args[args.index('--split')+1]=='test':
            retrieval_workers.add(args[args.index('--corpus')+1])
        if str(W/'src/train_lm.py') in args[1:3] and '--recipe' in args and args[args.index('--recipe')+1]=='full':
            full_workers.add(args[args.index('--scale')+1])
            continue
        script=next((x for x in args[1:3] if x in [str(W/'src/train_lm.py'),str(W/'src/align.py'),str(W/'src/align_microbatch.py')]),None)
        if script and '--scale' in args and '--stage' in args and '--smoke' not in args:
            workers.add((args[args.index('--scale')+1],args[args.index('--stage')+1],int(args[args.index('--seed')+1]) if '--seed' in args else 7))
    for r in rows:
        if r['status']!='DONE':r['status']='RUNNING' if (r['scale'],r['stage'],r['seed']) in workers else 'PENDING'
    data=j(W/'manifests/leakage_audit.json');case=j(W/'manifests/groups.json').get('counts',{});word=j(W/'manifests/word_import.json')
    body=f'# 实验状态\n\n更新时间 {now}。全部数量来自当前工作区。\n\n'
    if word:body+=f'本地 Word 共 {word["valid"]} 份可解析正文，补充索引收录 {word["index_supplement"]} 份。\n\n'
    if data:body+='正式 SFT 混合池共 '+str(sum(data['main_sft'].values()))+' 条。案件测试组 '+str(case.get('cases/test/eval','待核'))+' 个，训练与留出分组交集 '+str(data['training_eval_group_intersection'])+'。\n\n'
    body+='| 尺度 | 正式阶段 | 配方 | 种子 | 状态 | 最近步 / 计划步 | 运行目录 |\n|---|---|---|---:|---|---|---|\n'
    for r in rows:body+=f'| {r["scale"]} | {r["stage"]} | {r["recipe"]} | {r["seed"]} | {r["status"]} | {r["step"]} / {r["total"]} | [检查点和日志]({r["run"]}) |\n'
    memory=subprocess.run(['nvidia-smi','--query-gpu=index,memory.free','--format=csv,noheader,nounits'],capture_output=True,text=True)
    if memory.returncode==0:
        cards=[tuple(map(int,line.split(','))) for line in memory.stdout.splitlines() if line.strip()]
        body+='\n共享卡空闲显存（MiB）'+ '，'.join(f'GPU {i} 为 {v:,}' for i,v in cards)+'。新 GPU 作业的启动门槛为 61,440 MiB。\n'
        if cards and max(v for _,v in cards)<61440:
            body+='当前新 GPU 作业等待可用显存，已启动的训练按原检查点继续。\n'
    for corpus in ('laws','laws_cases'):
        dense=last(W/f'logs/dense_{corpus}.log')
        if dense.get('encoded'):
            body+=f"\nBGE-M3 {corpus} 已编码 {dense['encoded']:,} / {dense['total']:,} 个片段。详见[编码日志](logs/dense_{corpus}.log)。\n"
    progress={}
    for journal in (W/'branches/cpt_full/checkpoints').glob('*/cpt/*/events.jsonl'):
        scale=journal.parent.parent.parent.name
        event=last(journal)
        with journal.open() as f:
            total=json.loads(f.readline())['steps']
        state='DONE' if j(journal.parent/'complete.json') else 'RUNNING' if scale in full_workers else 'PENDING'
        progress['full_cpt_'+scale]=dict(step=event.get('step'),total=total,status=state,tokens=event.get('tokens'))
        body+=f"\n扩展 CPT {scale} · {state} · {event.get('step')}/{total} 步，累计有效 token {event.get('tokens',0):,}。[检查点]({journal.parent.relative_to(W)})\n"
    lock=j(W/'configs/final_lock.json')
    if lock:
        combos=lock['combinations']
        total=sum(len(conditions.split(',')) for _,_,conditions in combos)
        n=sum(lock['counts'].values())
        finished=0
        fixed=0
        for scale,stage,conditions in combos:
            for condition in conditions.split(','):
                folder=W/'results/test'/scale/stage/condition
                finished+=int(any(j(path).get('n')==n for path in folder.glob('*/complete.json')))
            fixed+=int(any(j(path).get('n',0)>0 for path in (W/'results/fixed_control/test'/scale/stage).glob('*/complete.json')))
        progress.update(configurations=len(combos),questions=n,panels_done=finished,panels_total=total,fixed_done=fixed)
        body+=f"\n## 正式评测\n\n[已锁定矩阵](configs/final_lock.json)中有 {len(combos)} 个模型配置，每种检索条件 {n:,} 题。按完整预测文件的完成记录计，自由生成已完成 {finished}/{total} 组，固定候选已完成 {fixed}/{len(combos)} 组。\n"
        from eval_progress import snapshot
        partial=snapshot(W,lock,now)
        progress['unfinished']=partial
        if partial:
            body+='\n[逐来源耗时与预算](reports/eval_budget.md)\n'
            for item in partial:
                body+=f"\n{item['scale']} / {item['stage']} / {item['condition']} 已写入 {item['count']}/{n} 题。{item['error'] or ''}\n"
        body+='\n| 语料 | CPU 独立检索题数 | 正式评测已缓存题数 | 正式检索状态 |\n|---|---:|---:|---|\n'
        selection=j(W/'results/retriever_selection.json')
        with (W/'splits/locked_test_inputs.jsonl').open() as f:
            keys=[hashlib.sha256(json.loads(line)['question'].encode()).hexdigest()+'.json' for line in f]
        for corpus in ('laws','laws_cases'):
            journal=W/f'results/locked_rank_cpu_{corpus}.jsonl'
            count=0
            if journal.exists():
                with journal.open('rb') as stream:
                    count=sum(line.endswith(b'\n') for line in stream)
            progress['cpu_'+corpus]=count
            methods=j(W/f'results/retrieval_test_{corpus}.json').get('methods',{})
            complete=all(methods.get(k,{}).get('n')==lock['counts']['stard'] for k in ('bm25','dense','hybrid','rerank'))
            available=set(os.listdir(selection['cache'][corpus]))
            cached=sum(key in available for key in keys)
            state='DONE' if complete and cached==n else 'RUNNING' if corpus in retrieval_workers else 'PENDING'
            progress['retrieval_'+corpus]=dict(cached=cached,total=n,status=state)
            body+=f"| {corpus} | {count}/{lock['counts']['stard']} | {cached}/{n} | {state} |\n"
    body+='\n[正式检索日志](logs/pipeline-test2-7-retrieval-test.log) · [CPU 检索日志](logs/locked_rank_cpu.log) · [扩展 CPT 日志](logs/test2-full-cpt.log) · [恢复命令](reports/reproduce.md)\n'
    body+='\n其余阶段见[验收记录](reports/acceptance.json)。\n\n[新增法规与检索对照](reports/word_source_zh.md) · [开发集开闭卷实测](reports/word_dev_zh.md) · [完整法规及案例库重排](reports/rerank_dev_zh.md) · [运行记录](runlog.md) · [离线仪表盘](reports/dashboard.html)\n'
    body+='\n当前项目 tmux 会话为 '+', '.join(s for s in sessions if s.startswith('b11'))+'。\n'
    for p,value in [(W/'STATUS.md',body),(W/'logs/heartbeat.json',json.dumps(dict(time=now,training=rows,evaluation=progress,sessions=[s for s in sessions if s.startswith('b11')]),ensure_ascii=False,indent=2))]:
        tmp=p.with_suffix('.tmp');tmp.write_text(value);tmp.replace(p)
if __name__=='__main__':
    main()
    from runlog import main as write_runlog
    write_runlog()
