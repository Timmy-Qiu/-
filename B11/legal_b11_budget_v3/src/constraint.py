"""Greedy maximum over tokens admitting a prefix of a single compact CAIL object."""
import regex,json
NUM=r'(?:0|[1-9][0-9]*)'
STR=r'"(?:[^"\\\x00-\x1f]|\\(?:["\\/bfnrt]|u[0-9a-fA-F]{4}))*"'
def array(atom):return r'\[(?:'+atom+'(?:,'+atom+r')*)?\]'
LANG=regex.compile(r'\{"articles":'+array(NUM)+',"charges":'+array(STR)+r'(?:,"penalty":\{"type":'+STR+r'(?:,"months":'+NUM+r')?\})?\}')
def prefix(text):return LANG.fullmatch(text,partial=True)
class Constrain:
    def __init__(self,t,n,stop=None):
        self.stop=t.eos_token_id if stop is None else stop
        self.t=t;self.n=n;self.masked=0;self.tokens=0;self.special=set(t.all_special_ids)
    def __call__(self,input_ids,scores):
        assert len(input_ids)==1
        self.tokens+=1
        prev=input_ids[0,self.n:].tolist()
        text=self.t.decode(prev,skip_special_tokens=False)
        m=prefix(text);assert m is not None
        if not m.partial:
            good=self.stop
        else:
            def legal(i):
                if i>=len(self.t) or i in self.special:return False
                candidate=self.t.decode(prev+[i],skip_special_tokens=False)
                return candidate!=text and prefix(candidate) is not None
            best=int(scores[0].argmax())
            if legal(best):return scores
            self.masked+=1;good=None
            for k in (32,512,8192,scores.shape[1]):
                choices=scores[0].topk(k).indices.tolist()
                good=next((i for i in choices if legal(i)),None)
                if good is not None:break
            if good is None:raise RuntimeError('no feasible token')
        scores.fill_(float('-inf'));scores[0,good]=0.
        return scores
if __name__=='__main__':
    from common import *
    n=0;accepted=0
    for r in rows(S/'train_sft.jsonl'):
        if r['source']!='cail':continue
        text=r['messages'][-1]['content'];m=prefix(text)
        n+=1;accepted+=int(m is not None and not m.partial)
    print('training shape coverage',accepted,n);assert accepted==n
    assert prefix('{"articles":[').partial and not prefix('{"articles":[],"charges":[]}{"')
    assert prefix('{"articles":["wrong"]') is None
