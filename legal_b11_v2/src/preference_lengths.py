"""Replay DPO input filtering and report whether response length predicts preference."""
import csv
import json
from transformers import AutoTokenizer
from pack import W,digest
from prepare import SYS
from unify import records


def main():
    summaries=[]
    for scale in ('test2','test3'):
        base=next((W.parent/scale/'models').glob('Qwen*'))
        tok=AutoTokenizer.from_pretrained(base,local_files_only=True)
        [end]=(W/'checkpoints'/scale/'dpo').glob('*/complete.json')
        lineage=json.loads((end.parent/'parent.json').read_text())
        for label,file in [('train','dpo2k_with_cases'),('dev','preference_dev')]:
            path=W/'splits'/f'{file}.jsonl'
            assert digest(path)==lineage['data' if label=='train' else 'dev_hash']
            rows=[];seen=set()
            for item in records(path):
                prefix=tok.apply_chat_template([dict(role='system',content=SYS),dict(role='user',content=item['prompt'])],tokenize=False,add_generation_prompt=True,enable_thinking=False)
                nx=len(tok.encode(prefix,add_special_tokens=False))
                chosen,rejected=(len(tok.encode(item[k],add_special_tokens=False))+1 for k in ('chosen','rejected'))
                if nx+max(chosen,rejected)>2048:continue
                assert item['id'] not in seen;seen.add(item['id'])
                rows.append(dict(id=item['id'],group=item['group_id'],chosen_tokens=chosen,rejected_tokens=rejected,
                                 character_delta=len(item['chosen'])-len(item['rejected'])))
                if label=='dev' and len(rows)==64:break
            journal=list(records(end.parent/'events.jsonl'))
            expected=next(r['prompts'] for r in journal if 'prompts' in r) if label=='train' else next(r['dev_preference_n'] for r in journal if 'dev_preference_n' in r)
            assert len(rows)==expected
            out=W/f'results/dpo_lengths_{scale}_{label}.csv'
            with out.open('w') as f:
                writer=csv.DictWriter(f,fieldnames=rows[0]);writer.writeheader();writer.writerows(rows)
            ties=sum(r['chosen_tokens']==r['rejected_tokens'] for r in rows)
            shorter=sum(r['chosen_tokens']<r['rejected_tokens'] for r in rows)
            summaries.append(dict(scale=scale,split=label,n=len(rows),equal_characters=sum(not r['character_delta'] for r in rows),
                equal_tokens=ties,chosen_shorter=shorter,chosen_longer=len(rows)-ties-shorter,
                shorter_answer_win_rate=(shorter+0.5*ties)/len(rows),pairs_hash=digest(out),tokenizer_hash=digest(base/'tokenizer.json')))
    with (W/'results/dpo_length_summary.csv').open('w') as f:
        writer=csv.DictWriter(f,fieldnames=summaries[0]);writer.writeheader();writer.writerows(summaries)


if __name__=='__main__':main()
