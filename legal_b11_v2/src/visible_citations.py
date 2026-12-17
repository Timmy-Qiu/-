"""Replay prompt truncation to identify citations in evidence actually shown."""
from functools import lru_cache
from transformers import AutoTokenizer
from eval_citation import citation,refs
from pack import W
from prepare import SYS,cite


@lru_cache(maxsize=3)
def tokenizer(scale):
    return AutoTokenizer.from_pretrained(next((W.parent/scale/'models').glob('Qwen*')),local_files_only=True)


def replay(row,question,hits):
    tok=tokenizer(row['scale'])
    cap=4096-(768 if row['task'] in ('cases','summary') else 256 if row['task']=='cail' else 96)
    if row['source']=='stard':question+='\n请只输出最相关的一个引用，格式为《法名》第X条。'
    if row['source']=='CMMLU':question+='\n只输出正确选项字母。'
    def prompt(block):
        user=(('资料：\n'+block+'\n\n') if block else '')+'问题：'+question
        return tok.apply_chat_template([dict(role='system',content=SYS),dict(role='user',content=user)],
            tokenize=False,add_generation_prompt=True,enable_thinking=False)
    if len(tok.encode(prompt('')))>cap:
        half=(cap-128)//2
        ids=tok.encode(question,add_special_tokens=False)
        question=tok.decode(ids[:half])+'\n[中段省略]\n'+tok.decode(ids[-half:])
    block='';seen=[];identifiers=set()
    for hit in hits:
        entry=hit['name']+'\n'+hit['body']
        truncated=len(tok.encode(prompt((block+'\n'+entry).strip())))>cap
        if truncated:
            room=cap-len(tok.encode(prompt(block)))-12
            if room<20:break
            entry=tok.decode(tok.encode(entry,add_special_tokens=False)[:room])
        block=(block+'\n'+entry).strip()
        seen.append(hit['chunk_id'])
        identifiers.update(refs(entry))
        if entry.startswith(hit['name']+'\n'):
            heading=citation(cite(hit['name']))
            if heading:identifiers.add(heading)
        if truncated:break
    assert seen==row['visible_evidence'] and len(tok.encode(prompt(block),add_special_tokens=False))==row['input_tokens']
    return identifiers
