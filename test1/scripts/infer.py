import argparse
import json
from evaluate import activate, answer
from common import ROOT,Search,load
p=argparse.ArgumentParser()
p.add_argument('question')
p.add_argument('--rag',action='store_true')
p.add_argument('--model',choices=['base','sft','cpt_sft','dpo','public_sft','npc_sft','best'])
p.add_argument('--retriever',choices=['hybrid','rerank','tfidf'],help='选择全库法条检索器')
p.add_argument('--rag-hops',type=int,choices=[1,2],help='融合检索跳数，默认使用调参结果')
args=p.parse_args()
if not args.rag and (args.retriever or args.rag_hops):
    p.error('选择检索器或跳数时请启用 --rag')
if args.retriever=='tfidf' and args.rag_hops:
    p.error('--rag-hops 适用于 hybrid 或 rerank 检索器')
selected = args.model or ('npc_sft' if args.rag else 'best')
stage=json.loads((ROOT/'results/validation_winner.json').read_text())['winner'] if selected=='best' else selected
model,tok=load()
if stage in ('public_sft','npc_sft') or args.retriever or args.rag_hops:
    from public_law import context, public_prompt
    docs = []
    if args.rag:
        if args.retriever == 'tfidf':
            from npc_rag import MixedSearch
            docs = MixedSearch().search(args.question)
        elif args.retriever == 'rerank':
            from rerank_rag import RerankSearch
            docs = RerankSearch().search(args.question,hops=args.rag_hops)
        else:
            from hybrid_rag import HybridSearch
            docs = HybridSearch().search(args.question,hops=args.rag_hops)
    question = context(args.question, docs) if docs else args.question
    formatted = public_prompt(tok, question)
    print(answer(activate(model,stage).eval(),tok,question,[],formatted,192)[0])
    for d in docs:
        print(d['source'], d['name'], d.get('published', ''), d.get('url', ''), d['id'])
else:
    docs=Search().query(args.question)[0] if args.rag else []
    print(answer(activate(model,stage).eval(),tok,args.question,docs)[0])
    for d in docs:
        print(d['id'],d['title'])
