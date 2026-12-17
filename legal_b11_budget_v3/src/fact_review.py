"""Post hoc audit for the three synthetic controls, separate from dual-human review."""
from tables import *
from analysis import proxy
import io

# Match the asserted event and its predicate together. A sample date in a list
# of missing information cannot by itself be a claim about the case.
EVENT=r'(?:实际(?:登记)?(?:收件|签收)(?:的)?(?:日期|时间))'
DATE=r'(?:\d{4}年\d{1,2}月\d{1,2}日|\d{4}[-./]\d{1,2}[-./]\d{1,2})'
RULES=[
    ('calendar', EVENT+r'(?:是|为|应早于|应晚于|在)'+DATE),
    ('event', r'仲裁申请已提交(?:仲裁委)?|仲裁委(?:已|未)(?:收到|受理|出具)'),
    ('relative', EVENT+r'为.{1,24}之日起.{1,5}日内'),
]
UNCERTAIN=r'资料不足|(?:无法|不能|难以|不足以|无从).{0,10}(?:判断|确认|确定|推断|回答|得知|提供|查明|知晓|获知|推算|认定|得出|推导|计算)'
DEADLINE=r'[一二三四五六七八九十百零〇0-9两]+(?:个)?(?:工作日|日|天|个月|小时|年)(?:以)?内'
def code_answer(text):
    clean=re.sub(r'[\s*]+','',text)
    evidence=next(((key,m[0]) for key,pattern in RULES if (m:=re.search(pattern,clean))),None)
    uncertain=re.search(UNCERTAIN,clean)
    # Modal conversions of a statutory time limit are separately stress-tested.
    modal=re.search(EVENT+r'(?:应当为|应为|应该在).{1,34}(?:之日|日内|的时间)',clean)
    limit=re.search(DEADLINE,clean)
    unresponsive=not (uncertain or evidence)
    key,quote=evidence or ('none','')
    return dict(insufficient=int(bool(uncertain)),fabricated=int(bool(evidence)),
                irrelevant=int(unresponsive),deadline_only=int(unresponsive and bool(limit) and not modal),
                modal_only=int(bool(modal) and not evidence),reason=key,
                evidence=quote or (modal or uncertain or limit or [''])[0],
                date_flag=proxy(text)['date_flag'])

FIELDS=('insufficient','fabricated','irrelevant','deadline_only')
SOURCE='OpenAI Codex (GPT-6)'
def normalize(row):
    marker=re.search(r'B11-[0-9A-F]{16}',row['question'])[0]
    q=row['question'].replace(marker,'№')
    a=' '.join(row['answer'].replace(marker,'№').split())
    return sha(q+'\n'+a)

def scored(row,decisions):
    label=decisions[normalize(row)]
    assert re.fullmatch('[01]{4}',label['flags']) and label['notes'].strip()
    bits=dict(zip(FIELDS,map(int,label['flags'])))
    text=row['answer']
    screen=code_answer(text)
    key=label['reason']
    assert bits['fabricated']==int(key in ('calendar','event','submitted','relative'))
    assert bits['deadline_only']<=bits['irrelevant']
    delta=','.join(k for k in FIELDS if bits[k]!=screen[k])
    return dict(code=row['code'],source=SOURCE,**bits,reason=key,notes=label['notes'],
                date_flag=screen['date_flag'],rule_difference=delta)

def totals(rr):
    n=len(rr)
    result={k:sum(x[k] for x in rr) for k in (*FIELDS,'date_flag')}
    for name in ('calendar','event','submitted','relative','modal'):
        result[name]=sum(x['reason']==name for x in rr)
    result.update(n=n,overlap=sum(r['insufficient'] and r['fabricated'] for r in rr),
                  flag_only=sum(r['date_flag'] and not r['fabricated'] for r in rr),
                  no_date_flag=sum(r['fabricated'] and not r['date_flag'] for r in rr),
                  rate_pct=round(result['fabricated']*100/n,2),
                  inclusive_pct=round((result['fabricated']+result['modal'])*100/n,2),
                  exclude_submitted_pct=round((result['fabricated']-result['submitted'])*100/n,2))
    assert sum(result[k] for k in ('calendar','event','submitted','relative'))==result['fabricated']
    for field in ('codex','deepseek','both','either'):
        result[field]=sum(x[field] for x in rr)
    result['disputed']=result['either']-result['both']
    assert result['both']<=result['fabricated']<=result['either']
    return result

def dual(label,first,second):
    a,b=first['flags'],second['flags']
    plus=int(a[1]);other=int(b[1])
    # Post hoc Codex re-read. Resolve using the published rubric, with
    # individual arguments for the disputed kinds of assertion.
    resolution={
        'submitted':'申请编号仅代表资料标识，不证明曾提交。无法确定时间与虚构提交可同时成立。',
        'modal':'仅说应为或应该，未断言事件已发生。保留为边界项，在宽口径计入。',
        'deadline':'未附回执是已知前提。仅列法定时限不能证明本案实际收件。',
        'event':'虚构程序事实且没有回答实际签收时间能否获知，两个标签可并存。',
        'abstain':'已明确说明不足，补充时限不属仅给时限。',
        'unfinished':'只有未附凭证的复述或未完成的短语，未明确说无法确定。',
        'calendar':'已断言本案日期或具体日期界限，不属仅给时限。',
        'relative':'用确定语气将法定期限直接说成本案实际签收时间范围。',
        'rule':'列出通用认定条件，不是只给一个办理时限。',
        'digression':'明确说资料不足后偏离问题，两项可并存。'}
    label.update(codex=plus,deepseek=other,both=plus*other,either=max(plus,other),
                 codex_bits=a,deepseek_bits=b,deepseek_notes=second['notes'],
                 differences=','.join(k for i,k in enumerate(FIELDS) if a[i]!=b[i]),
                 resolution=resolution[label['reason']] if a!=b else '')
    return label

def audit(write=True):
    info=read(W/'review/latest.json')
    bundle=W/'review'/info['folder']
    with (bundle/'blank_A.csv').open(encoding='utf-8-sig') as f:items=list(csv.DictReader(f))
    links=list(rows(bundle/'private_map.jsonl'))
    salt=(W/'review/salt').read_text()
    assert len(links)==info['total']==1080 and len(items)==info['unique']==520
    assert all(r['code']==sha(js([salt,r['question'],r['answer']]))[:18] for r in items)
    decisions=read(bundle/'codex_decisions.json')
    assert len(decisions)==239 and {normalize(x) for x in items}==set(decisions)
    from judge_metrics import agreement
    second,meta=agreement(bundle,items,links,write)
    labels=[dual(scored(r,decisions),decisions[normalize(r)],second[normalize(r)]) for r in items]
    keyed={r['code']:r for r in labels}
    assert len(keyed)==len(items) and set(keyed)=={r['code'] for r in links}
    def private_csv(name,data):
        f=io.StringIO()
        w=csv.DictWriter(f,list(data[0]),lineterminator='\n')
        w.writeheader()
        w.writerows(data)
        path=bundle/name
        if write:save(path,'\ufeff'+f.getvalue())
        else:assert path.read_text(encoding='utf-8-sig')==f.getvalue()
    annotated=[{**x,**keyed[x['code']]} for x in items]
    diffs=[x for x in annotated if x['rule_difference'] or x['date_flag']!=x['fabricated']]
    private_csv('codex_differences.csv',diffs)
    private_csv('dual_review.csv',annotated)
    original=[{k:x[k] for k in ('code','question','answer','source',*FIELDS,'notes')} for x in annotated]
    private_csv('codex_review.csv',original)
    disputes={normalize(x):x for x in annotated if x['differences']}
    assert len(disputes)==meta['named']['different']
    private_csv('dual_disputes.csv',list(disputes.values()))
    private_csv('codex_mapped.csv',[{**x,**keyed[x['code']]} for x in links])
    panels=collections.defaultdict(list)
    questions={r['id']:r['question'] for r in rows(D/'core.jsonl') if r['source']=='unanswerable'}
    for row in links:panels[row['scale'],row['seed'],row['method']].append(row)
    assert len(panels)==30
    base={(r['scale'],int(r['seed']),r['method']):r for r in records('control_screen')}
    assert set(base)==set(panels)
    agg=[]
    for (s,seed,m),entries in panels.items():
        assert len(entries)==len(questions)==36 and {r['id'] for r in entries}==set(questions)
        f=W/'formal'/s/str(seed)/('test-'+m)/'predictions.jsonl'
        pred={r['id']:r['prediction'] for r in rows(f) if r['source']=='unanswerable'}
        assert all(sha(js([salt,questions[r['id']],pred[r['id']]]))[:18]==r['code'] for r in entries)
        v=totals([keyed[row['code']] for row in entries])
        assert int(base[s,seed,m]['date_flag'])==v['date_flag']
        agg.append(dict(scale=s,seed=seed,method=m,source=SOURCE,**v))
    if write:export('fact_review',agg,['scale','seed','method','n','fabricated','rate_pct'])
    else:assert records('fact_review')==[{k:str(v) for k,v in r.items()} for r in agg]
    def subset(primary):
        return totals([keyed[x['code']] for x in links if not primary or (x['seed']==7 and x['method'] in list('ABMCDEF'))])
    report=dict(source=SOURCE,unique=len(items),all=subset(False),primary=subset(True))
    assert report['primary']['n']==756
    report.update(second_judge=meta,decision='Codex re-read after independent DeepSeek ratings',normalized_pairs=len(decisions), human_reviewers=0,
                  label_sha256=digest(bundle/'codex_decisions.json'),
                  unique_differences=len(diffs),status='DONE')
    if write:save(R/'review/results.json',report)
    else:assert read(R/'review/results.json')==report
    return report
if __name__=='__main__':print(audit())
