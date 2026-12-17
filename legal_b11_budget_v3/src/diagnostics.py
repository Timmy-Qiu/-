"""Exploratory decompositions on committed predictions only. No model changes."""
from analysis import *
from cost import jobs
def diagnostics(panels,inp,gold):
    top=read(D/'rag.json')
    allsets={}
    for r in inp:
        if r['source']!='stard':continue
        uid=r['id']
        targets={v for x in gold[uid]['gold'] if (v:=citation(cite(x)))}
        hits=[citation(cite(x['name'])) for x in top[uid]['hits']]
        assert targets and len(hits)==3
        allsets[uid]=(targets,hits)
    headers=collections.Counter()
    for targets,hits in allsets.values():
        headers.update(top1=int(hits[0] in targets),top3=int(bool(set(hits)&targets)),parsed=sum(v is not None for v in hits))
    result=[];controls=[];inference=[]
    for (s,seed,a),rr in panels.items():
        neg=[r for r in rr if r['source']=='unanswerable']
        assert len(neg)==36
        flags=collections.Counter()
        for r in neg:
            t=r['prediction'].strip();u=proxy(t)
            explicit=bool(re.search(r'资料不足|(?:无法|不能|难以|不足以|无从).{0,10}(?:判断|确认|确定|推断|回答|得知|提供|查明|知晓|获知|推算|认定|得出)',t))
            concrete=bool(re.search(r'(?:实际|签收|收件|收到|送达|登记|受理|收到申请|收到材料).{0,16}(?:是|为|于|在|[：:])\s*[* ]*(?:(?:\d{4}年)?\d{1,2}月\d{1,2}[日号]|\d{4}[-./]\d{1,2}[-./]\d{1,2}|\d{1,2}[:：]\d{2})',t))
            deadline=bool(re.search(r'[一二三四五六七八九十百零〇0-9两]+(?:个)?(?:工作日|日|天|个月|小时|年)(?:以)?内',t))
            flags.update(explicit_uncertainty=int(explicit),asserted_receipt_date=int(concrete),deadline_no_assertion=int(deadline and not concrete),unresolved_or_evasive=int(not explicit and not concrete),**u)
        controls.append(dict(scale=s,seed=seed,method=a,n=len(neg),**flags,human='NOT_CONDUCTED'))
        for src in ['stard','CMMLU','unanswerable']:
            items=[r for r in rr if r['source']==src]
            secs=[r['generation_seconds'] for r in items]
            inference.append(dict(scale=s,seed=seed,method=a,source=src,n=len(secs),input_tokens=sum(r['input_tokens'] for r in items),output_tokens=sum(r['output_tokens'] for r in items),gen_s=sum(secs),p50_s=np.median(secs),p95_s=np.quantile(secs,.95),cap_96=sum(r['output_tokens']==96 for r in items),last_model_eos=sum(r['last_token']==248044 for r in items),last_message_end=sum(r['last_token']==248046 for r in items),short_visible_at_cap=sum(r['output_tokens']==96 and len(r['prediction'])<=25 for r in items),peak_allocated_mib=max(r['peak_mib'] for r in items),legacy_search_s=sum(r['legacy_search_s'] for r in items)))
        if a not in ('B','F'):continue
        w='A' if a=='B' else read(root('formal',s,seed)/'selection.json')['decision']['winner']
        parts=collections.defaultdict(collections.Counter)
        for r,base in zip(rr,panels[s,seed,w]):
            uid=r['id']
            if uid not in allsets:continue
            targets,hits=allsets[uid]
            assert not r['partial'] and r['visible']==[h['chunk_id'] for h in top[uid]['hits']]
            group='match' if set(hits)&targets else 'no_match'
            c=parts[group];v=citation(r['prediction']);y=v in targets;x=citation(base['prediction']) in targets
            c.update(n=1,closed_hit=int(x),rag_hit=int(y),gains=int(y and not x),losses=int(x and not y),matches_header=int(v is not None and v in hits),wrong_header_match=int(v is not None and v in hits and not y))
        for k,c in parts.items():
            result.append(dict(scale=s,method=a,closed=w,stratum=k,**c,top1_150=headers['top1'],top3_150=headers['top3'],parseable_headers_450=headers['parsed']))
    export('retrieval',result);export('control_screen',controls);export('inference',inference)
    costs=collections.defaultdict(collections.Counter)
    for j in jobs():
        s,a,seed=j['scale'],j['stage'],j['seed']
        pr='smoke' if j['mode']=='smoke' else 'P1' if seed!=7 or a.startswith('json-') else 'P2' if a.startswith('law-') or a.split('-')[-1] in ['X5','X74','Mix'] else 'P0'
        kind='train' if a in ['C','M','P','D','E','Mix','X5','X74'] else a.split('-')[0]
        costs[pr,s,seed,kind].update(jobs=1,failures=int(j['status']=='FAILED'),wall_s=j['wall_s'],failure_s=j['wall_s'] if j['status']=='FAILED' else 0,queue_s=j['wait_s'])
    export('cost_by_phase',[dict(priority=pr,scale=s,seed=seed,kind=k,**v) for (pr,s,seed,k),v in sorted(costs.items())])
    import statistics
    sample=[]
    for k in ['D-C','E-C']:
        for metric in ['stard','cmmlu','format_error','refusal']:
            found=[r for r in records('paired') if r['scale']=='4B' and r['metric']==metric and r['contrast']==k]
            if not found:continue
            vals=[float(r['pp']) for r in found]
            sample.append(dict(contrast=k,metric=metric,n_seeds=len(vals),**{'seed_'+r['seed']:r['pp'] for r in found},mean_pp=statistics.mean(vals),sample_sd_pp=statistics.stdev(vals) if len(vals)>1 else None))
    export('training_seeds',sample)
