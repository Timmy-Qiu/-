"""Prepare a reproducible, local-only review of distinct held-out case groups."""
import csv
import json

from laws import W, sha
from pack import digest
from unify import records


def sample(inputs, predictions, per_source=25):
    groups = {}
    for row in inputs:
        if row['source'] not in ('summary','cases'):
            continue
        group = row['group_id']
        key = sha('7/review/question/'+row['id'])
        if group not in groups or key < groups[group][0]:
            groups[group] = key, row
    selected = {}
    for source in ('summary','cases'):
        pool = sorted((key,r) for key,r in groups.values() if r['source']==source)
        if len(pool) < per_source:
            raise ValueError('冻结输入中的独立盲评组不足 '+source)
        selected.update((row['id'], row) for _,row in pool[:per_source])
    answers = {}
    for row in predictions:
        ident = row['id']
        if ident not in selected:
            continue
        run = [row[k] for k in ('scale','stage','condition','model_hash')]
        rank = sha(json.dumps([7,ident,*run]))
        if ident not in answers or rank < answers[ident][0]:
            answers[ident] = rank,run,row['prediction']
    assert answers.keys() == selected.keys()
    result = []
    for ident,(rank,run,text) in answers.items():
        result.append((rank[:12],ident,run,selected[ident]['question'],text))
    assert len({r[0] for r in result})==len(result)
    return sorted(result)


def main():
    locked = W/'splits/locked_test_inputs.jsonl'
    lock = json.loads((W/'configs/final_lock.json').read_text())
    assert digest(locked)==lock['input_hash']
    pool = sample(records(locked), records(W/'results/predictions.jsonl'))
    key = {rid:[ident,*run] for rid,ident,run,_,_ in pool}
    private = W/'processed/reviewer_materials'
    private.mkdir(exist_ok=True)
    form = private/'rating_form.csv'
    columns = ['盲评编号','脱敏输入','回答','事实一致性_1至5','依据支持_1至5','完整性_1至5','评语']
    rows = [[rid,question,answer] for rid,_,_,question,answer in pool]
    if form.exists():
        with form.open(newline='') as f:
            header,*existing = csv.reader(f)
        assert header==columns and [r[:3] for r in existing]==rows, '已有评分表与冻结预测不一致'
    else:
        temp = form.with_suffix('.part')
        with temp.open('w',newline='') as f:
            w=csv.writer(f)
            w.writerow(columns)
            w.writerows([*r,'','','',''] for r in rows)
        temp.replace(form)
    key_path=private/'key.json'
    if key_path.exists():
        assert json.loads(key_path.read_text())==key
    else:
        key_path.write_text(json.dumps(key,indent=2))
    with form.open(newline='') as f:
        rated=sum(all(r[k] in ('1','2','3','4','5') for k in columns[3:6]) for r in csv.DictReader(f))
    (W/'reports/human_review_status.md').write_text(
        f'已按案件组抽取 50 份匿名盲评材料，司法摘要与案例各 25 份。三项评分均已填写 {rated}/50 份。'
        '评分表保存在项目本地 processed/reviewer_materials/rating_form.csv。\n')


if __name__=='__main__':
    main()
