from common import *
from eval_citation import citation,refs
from reward import CIT
import numpy as np,math
SUBJECTS='婚姻家庭 劳动纠纷 交通事故 债权债务 刑事辩护 合同纠纷 房产纠纷 侵权 公司法 医疗纠纷 拆迁安置 行政诉讼 建设工程 知识产权 综合咨询 人身损害 涉外法律 海事海商 消费权益 抵押担保'.split()
def common(a,b):
    a,b=set(a),set(b);return np.array([len(a&b),len(a),len(b)],dtype=float)
def rate(success,den=1):return [float(success),float(den)]
def rouge(a,b,n):
    p=collections.Counter(a[i:i+n] for i in range(len(a)-n+1));g=collections.Counter(b[i:i+n] for i in range(len(b)-n+1))
    shared=sum((p&g).values());return 2*shared/max(1,sum(p.values())+sum(g.values()))
def lcs(a,b):
    # Bit-parallel longest common subsequence over Unicode characters.
    masks=collections.defaultdict(int)
    for i,c in enumerate(b):masks[c]|=1<<i
    s=0
    for c in a:
        x=masks[c]|s;s=x & ~(x-((s<<1)|1))
    return s.bit_count()
def cail_labels(parsed, field):
    values=parsed.get(field)
    if not isinstance(values,list):
        return set()
    expected=int if field=='articles' else str
    return {v if type(v) is expected else ('invalid',json.dumps(v,ensure_ascii=False,sort_keys=True)) for v in values}


def measures(r,g):
    text=r['prediction'].strip();s=r['source'];out={};gold=g.get('gold')
    if s=='LawBench':
        opts=SUBJECTS if r['task']=='2-4' else list('ABCDE' if r['task']=='2-8' else 'ABCD')
        key=gold if r['task']=='2-4' else gold[6] if r['task']=='2-8' else gold[5]
        found={v for v in opts if v in text};assert key in opts
        out['official_accuracy']=rate(found=={key});out['official_abstention']=rate(not found)
    elif s=='CMMLU':out['accuracy']=rate(text==gold)
    elif s in ('cases','stard'):
        target={c for v in gold if (c:=citation(cite(v))) is not None}
        if target:
            pred=refs(text);t,p,total=common(pred,target)
            out['citation_micro_f1']=[2*t,p+total];out['citation_precision']=rate(t,p);out['citation_recall']=rate(t,total)
            out['no_citation']=rate(not pred);out['false_refusal']=rate(text=='资料不足')
            if s=='stard':out['strict_hit1']=rate(citation(text) in target)
    elif s=='cail':
        try:parsed=json.loads(text);valid=isinstance(parsed,dict)
        except ValueError:parsed={};valid=False
        if not valid:parsed={}
        out['parsed_json']=rate(valid)
        for k in ['articles','charges']:
            if not gold.get(k):continue
            p=cail_labels(parsed,k)
            out[k+'_missing_or_invalid']=rate(not p or any(isinstance(label,tuple) for label in p))
            t,npred,ng=common(p,gold[k]);out[k+'_micro_f1']=[2*t,npred+ng];out[k+'_set_em']=rate(p==set(gold[k]))
        if 'penalty' in gold:
            p=parsed.get('penalty') or {};p=p if isinstance(p,dict) else {};right=p.get('type')==gold['penalty']['type']
            out['penalty_accuracy']=rate(right)
            missing=not isinstance(p.get('type'),str) or not p['type'].strip()
            out['penalty_type_missing']=rate(missing)
            out['penalty_type_incorrect_given_output']=rate(not missing and not right,not missing)
            if gold['penalty']['type']=='有期徒刑':
                m=p.get('months');ok=right and type(m) in (float,int) and math.isfinite(m) and m>=0
                out['months_parse_coverage']=rate(ok);out['months_mae']=rate(abs(m-gold['penalty']['months']) if ok else 0,int(ok));out['wrong_penalty_type']=rate(not right and not missing);out['months_missing_or_invalid_given_type']=rate(right and not ok,right)
    elif s=='unanswerable':out['correct_refusal']=rate(text.strip('。')=='资料不足')
    if s in ('cases','summary') and g.get('answer'):
        a=re.sub(r'\s','',text);b=re.sub(r'\s','',g['answer'])
        out.update(char_rouge1=rate(rouge(a,b,1)),char_rouge2=rate(rouge(a,b,2)),char_rougeL=rate(2*lcs(a,b)/max(1,len(a)+len(b))))
    return out
def checked(p,expected=None):
    c=read(p/'complete.json');f=p/'predictions.jsonl'
    assert digest(f)==c['sha256']
    rr=list(rows(f));keys=[r['id'] for r in rr]
    assert len(keys)==len(set(keys))==c['n'] and (expected is None or expected==keys)
    assert all(r['model_hash']==c['model_hash'] and r['run']==c['run'] and r['checksum']==sha(js({k:v for k,v in r.items() if k!='checksum'})) for r in rr)
    return rr
def select(base):
    smoke=base.parents[1].name=='smoke'
    gold={r['id']:r for r in rows(S/'stard_development.jsonl') if r['split']=='dev'}
    keys=list(gold)[:2 if smoke else 64]
    scores={};provenance={}
    for a in 'CDE':
        p=base/('dev-'+a)
        rr=checked(p,keys)
        scores[a]=int(sum(measures(r,gold[r['id']])['strict_hit1'][0] for r in rr))
        provenance[a]=digest(p/'complete.json')
    result=dict(winner=max('CDE',key=scores.get),hits=scores,n=len(keys),receipts=provenance)
    p=base/'selection.json'
    if p.exists():assert read(p)['decision']==result
    else:save(p,dict(utc=now(),decision=result))
    return result['winner']
