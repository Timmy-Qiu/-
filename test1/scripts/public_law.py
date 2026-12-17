"""Prepare the STARD article index and a reproducible, source-balanced SFT run."""
import json
import random
import re
import zipfile
from pathlib import Path

import joblib
import numpy as np
from sklearn.feature_extraction.text import TfidfVectorizer
from common import ROOT, CFG

OUT = ROOT / 'data/public_law_sft'
INDEX = ROOT / 'indexes/stard.joblib'
SYSTEM = '依据提供的法条快照完成用户要求。回答咨询时简要说明依据并引用法条名称。证据不足时说明缺少什么。'


def public_prompt(tok, question):
    return tok.apply_chat_template([dict(role='system', content=SYSTEM),
                                    dict(role='user', content=question)],
                                   tokenize=False, add_generation_prompt=True, enable_thinking=False)


def context(question, docs):
    docs = [dict(d, name=f"{d['name']}（{d['source']}，公布 {d['published']}，施行 {d.get('effective') or '见原文'}）") if d.get('published') else d for d in docs]
    passages = [f"{d['name']}：{d['content'][:600]}" for d in docs]
    return '参考资料：\n' + '\n'.join(passages) + '\n问题：' + question


class ArticleSearch:
    def __init__(self):
        self.docs, self.encoder, matrix = joblib.load(INDEX)
        self.postings = matrix.T.tocsr()

    def search(self, question, k=3):
        scores = (self.encoder.transform([question]) @ self.postings).tocsr()
        order = np.lexsort((scores.indices, -scores.data))[:k]
        return [self.docs[i] for i in scores.indices[order]]


def prepare(continuation=False):
    from transformers import AutoTokenizer
    from common import MODEL
    tok = AutoTokenizer.from_pretrained(MODEL)
    OUT.mkdir(exist_ok=True)
    output = ROOT / 'data/npc_sft' if continuation else OUT
    output.mkdir(exist_ok=True)
    rng = random.Random(CFG['seed'] + int(continuation))
    with zipfile.ZipFile(ROOT / 'data/stard/release.zip') as archive:
        prefix = 'STARD-main/data/'
        docs = [json.loads(s) for s in archive.open(prefix + 'corpus.jsonl')]
        queries = json.loads(archive.read(prefix + 'queries.json'))
        splits = {s: {int(line.split(b'\t')[0]) for line in archive.read(prefix + 'example/' + s + '.query.txt').splitlines()} for s in ['train', 'dev']}
    assert splits['train'].isdisjoint(splits['dev'])
    for d in docs:
        d['content'] = d['content'].replace('\\n', '\n').strip()
    if not continuation:
        encoder = TfidfVectorizer(analyzer='char', ngram_range=(1, 2), min_df=2, sublinear_tf=True, dtype=np.float32)
        matrix = encoder.fit_transform(d['name'] + ' ' + d['content'] for d in docs)
        tmp = INDEX.with_suffix('.tmp')
        joblib.dump((docs, encoder, matrix), tmp)
        tmp.replace(INDEX)
    search = ArticleSearch()
    by_id = {d['id']: d for d in docs}
    by_name = {d['name'].removeprefix('中华人民共和国'): d for d in docs}
    train, dev = [], []
    seen = set()
    used_ids = set()
    if continuation:
        for split_name in ('train', 'dev'):
            for line in (OUT / (split_name + '.jsonl')).read_text().splitlines():
                old = json.loads(line)
                used_ids.add((old['source'], old['id']))
                question = old['prompt'].rsplit('问题：', 1)[-1].split('\n请选择')[0]
                seen.add(re.sub(r'\s+', '', question))
    def add(dest, source, key, question, prompt, answer):
        key_text = re.sub(r'\s+', '', question)
        if (source, key) in used_ids or not key_text or key_text in seen or not answer.strip():
            return False
        if len(tok.encode(public_prompt(tok, prompt))) + len(tok.encode(answer)) + 1 > 512:
            return False
        dest.append(dict(source=source, id=key, prompt=prompt, answer=answer))
        seen.add(key_text)
        return True
    rng.shuffle(queries)
    for split, dest, count in [('dev', dev, 12), ('train', train, 96 if continuation else 48)]:
        for q in queries:
            if len(dest) >= count:
                break
            if q['query_id'] not in splits[split]:
                continue
            question, gold = q['问题'], set(q['match_id'])
            ranked = search.search(question, 5)
            if len(dest) >= count or not gold:
                continue
            target = by_id[min(gold)]
            other = next((d for d in ranked if d['id'] not in gold and d['name'] != target['name']), None)
            if not other:
                continue
            choices = [target, other]
            rng.shuffle(choices)
            task = context(question, choices) + '\n请选择最相关的一条，只输出法条名称。'
            add(dest, 'STARD', q['query_id'], question, task, target['name'])
        assert len(dest) == count
    citation = re.compile(r'《([^》]+)》(第[零〇一二三四五六七八九十百千万两]+条)')
    for subset in ['Pair', 'Triplet']:
        path = next((ROOT / 'data/disc_law_sft').glob('*' + subset + '*.jsonl'))
        with path.open() as f:
            pool = [q for line in f if (q := json.loads(line))['id'].startswith('legal_question_answering_') and citation.search(q['output'])]
        rng.shuffle(pool)
        used = 0
        for q in pool:
            name = ''.join(citation.search(q['output']).groups()).removeprefix('中华人民共和国')
            if name not in by_name:
                continue
            question = q['input'].split('<问题>：')[-1].strip()
            if subset == 'Triplet' and '<问题>：' not in q['input']:
                continue
            dest = dev if used < 6 else train
            used += add(dest, 'DISC-' + subset, q['id'], question, context(question, [by_name[name]]), q['output'])
            if used == (54 if continuation else 30):
                break
        assert used == (54 if continuation else 30)
    for name, records in [('train', train), ('dev', dev)]:
        (output / (name + '.jsonl')).write_text(''.join(json.dumps(r, ensure_ascii=False) + '\n' for r in records))
    if not continuation:
        score_retrieval(search, queries, splits['dev'])


def score_retrieval(search, queries, dev_ids):
    scores = {name: [] for name in ('hit_at_3', 'recall_at_3', 'recall_at_5')}
    for q in queries:
        gold = set(q['match_id'])
        if q['query_id'] in dev_ids and gold:
            ids = [d['id'] for d in search.search(q['问题'], 5)]
            top3 = len(gold.intersection(ids[:3]))
            scores['hit_at_3'].append(bool(top3))
            scores['recall_at_3'].append(top3 / len(gold))
            scores['recall_at_5'].append(len(gold.intersection(ids)) / len(gold))
    metrics = dict(articles=len(search.docs), queries=len(queries), scored_dev=len(scores['hit_at_3']))
    metrics.update({k: float(np.mean(v)) for k, v in scores.items()})
    (ROOT / 'results/stard_retrieval.json').write_text(json.dumps(metrics, indent=2))
    print(metrics)


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--continuation", action="store_true")
    prepare(parser.parse_args().continuation)
