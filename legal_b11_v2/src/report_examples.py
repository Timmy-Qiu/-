"""Select anonymized paired examples without exporting prompts or case narratives."""
import json

from eval_citation import citation, refs
from laws import sha
from pack import W
from prepare import cite
from unify import records


def rows():
    target={r['id']:{v for name in r['gold'] if (v:=citation(cite(name)))}
            for r in records(W/'splits/test_gold.jsonl') if r['id'].startswith('stard-')}
    by_id={}
    for r in records(W/'results/predictions.jsonl'):
        if (r['scale'],r['stage'],r['source'])!=('test2','base','stard'):
            continue
        by_id.setdefault(r['id'],{})[r['condition']]=r
    selected={}
    def outcome(ref,gold):
        if ref is None:return '未输出可严格解析的单条引用'
        if ref in gold:return '严格命中'
        if any(ref[0]==v[0] for v in gold):return '法名一致，条款不符'
        return '引用不在金标集合'
    for key in sorted(by_id,key=lambda k:sha('7/example/'+k)):
        items=by_id[key]
        if 'closed' not in items or 'laws' not in items:continue
        gold=target[key]
        closed=citation(items['closed']['prediction']);opened=citation(items['laws']['prediction'])
        cls=('闭卷未中、开卷命中' if closed not in gold and opened in gold else
             '闭卷命中、开卷未中' if closed in gold and opened not in gold else
             '两条件均未命中' if closed not in gold else '两条件均命中')
        selected.setdefault(cls,(sha(key)[:12],cls,len(gold),outcome(closed,gold),outcome(opened,gold),len(items['laws']['visible_evidence'])))
    return list(selected.values())
