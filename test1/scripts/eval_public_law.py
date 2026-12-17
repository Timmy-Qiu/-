"""Compare the parent and new adapter on the same held-out answer tokens."""
import json
from collections import defaultdict

import torch
from common import ROOT, load
from evaluate import activate, answer
from public_law import OUT, ArticleSearch, context, public_prompt


@torch.inference_mode()
def main(stage_name="public_sft"):
    npc = stage_name == "npc_sft"
    folder = ROOT / "data/npc_sft" if npc else OUT
    model, tok = load()
    records = [json.loads(s) for s in (folder / 'dev.jsonl').read_text().splitlines()]
    metrics = {}
    for stage in (('public_sft','npc_sft') if npc else ('sft','public_sft')):
        adapter = activate(model, stage).eval()
        groups = defaultdict(list)
        choices = []
        for row in records:
            prefix = tok.encode(public_prompt(tok, row['prompt']), add_special_tokens=False)
            target = tok.encode(row['answer'], add_special_tokens=False) + [tok.eos_token_id]
            ids = torch.tensor([prefix + target], device='cuda')
            labels = ids.clone()
            labels[:, :len(prefix)] = -100
            with torch.autocast('cuda', dtype=torch.bfloat16):
                loss = adapter(input_ids=ids, labels=labels, use_cache=False).loss
            groups[row['source']].append((len(target), loss.item()))
            if row['source'] == 'STARD':
                output = answer(adapter, tok, row['prompt'], [], public_prompt(tok, row['prompt']), 64)[0]
                choices.append(dict(id=row['id'], expected=row['answer'], output=output, exact=output.strip() == row['answer']))

        metrics[stage] = {name: dict(examples=len(vals), answer_token_nll=sum(n*v for n,v in vals)/sum(n for n,v in vals)) for name, vals in groups.items()}
        metrics[stage]['STARD']['exact_choices'] = sum(r['exact'] for r in choices)
        (ROOT / (f'results/{stage_name}_{stage}_stard_choices.json' if npc else f'results/{stage}_stard_choices.json')).write_text(json.dumps(choices, indent=2, ensure_ascii=False))
        if stage == stage_name:
            question = '合伙人清偿合伙债务超过自己应承担的份额，可以向谁追偿？'
            if npc:
                from npc_rag import MixedSearch
                question = '根据《民法典》第973条，合伙人清偿合伙债务超过自己应当承担的份额，能向谁追偿？'
                docs = MixedSearch().search(question)
            else:
                docs = ArticleSearch().search(question)
            prediction = answer(adapter, tok, question, [], public_prompt(tok, context(question, docs)), 192)[0]
            metrics['rag_example'] = dict(question=question, articles=[(d['id'], d['name']) for d in docs], output=prediction)
        model = adapter.unload()
    (ROOT / f'results/{stage_name}_eval.json').write_text(json.dumps(metrics, indent=2, ensure_ascii=False))


if __name__ == '__main__':
    import argparse
    parser = argparse.ArgumentParser()
    parser.add_argument("--stage",choices=["public_sft","npc_sft"],default="public_sft")
    main(parser.parse_args().stage)
