"""CPU checks using only training responses as a replay fixture."""
from common import *
from constraint import Constrain,prefix
from transformers import AutoTokenizer
import torch
def test():
    t=AutoTokenizer.from_pretrained(model('4B'),local_files_only=True)
    examples=[r['messages'][-1]['content'] for r in rows(S/'train_sft.jsonl') if r['source']=='cail']
    train=examples[::250];size=len(t)
    checked=0
    for text in train:
        prompt=[1,2,3];hook=Constrain(t,len(prompt),248044)
        for i in ids(t,text):
            scores=torch.zeros((1,size));scores[0,i]=10
            out=hook(torch.tensor([prompt]),scores)
            assert out.argmax().item()==i
            prompt.append(i);checked+=1
        scores=torch.zeros((1,size));scores[0,ids(t,'{')[0]]=5
        assert hook(torch.tensor([prompt]),scores).argmax().item()==248044
    scores=torch.zeros((1,size));scores[0,t.eos_token_id]=100;scores[0,ids(t,'{')[0]]=50
    assert Constrain(t,1)(torch.tensor([[1]]),scores).argmax().item()==ids(t,'{')[0]
    save(W/'logs/constraint_test.json',dict(training_examples_checked=len(train),prefixes=checked,forced_eos=True,premature_eos_rejected=True,hash=digest(W/'src/constraint.py')))
if __name__=='__main__':test()
