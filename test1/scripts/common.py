import json
from pathlib import Path
import re
import time
import joblib
from sklearn.decomposition import TruncatedSVD
from sklearn.preprocessing import normalize
from sklearn.feature_extraction.text import TfidfVectorizer

ROOT=Path(__file__).resolve().parents[1]
CFG=json.loads((ROOT/'configs/experiment.json').read_text())
MODEL=ROOT/'models/Qwen3.5-27B'
def rows(name):
    return [json.loads(line) for line in (ROOT/f'data/prepared_v1/{name}.jsonl').open()]
def build():
    docs=rows('documents')
    encoder=TfidfVectorizer(analyzer='char',ngram_range=(1,3),sublinear_tf=True)
    matrix=encoder.fit_transform([d['title']+' '+d['text'] for d in docs])
    projection=TruncatedSVD(n_components=96,random_state=CFG['seed'])
    embeddings=normalize(projection.fit_transform(matrix))
    joblib.dump((docs,encoder,matrix,projection,embeddings),ROOT/'indexes/statutes.joblib')
class Search:
    def __init__(self):
        self.docs,self.encoder,self.matrix,self.projection,self.embeddings=joblib.load(ROOT/'indexes/statutes.joblib')
    def query(self,q):
        start=time.perf_counter()
        vector=self.encoder.transform([q])
        dense=normalize(self.projection.transform(vector))
        scores=0.5*(self.matrix@vector.T).toarray().ravel()+0.5*(self.embeddings@dense.T).ravel()
        ids=scores.argsort()[::-1][:CFG['top_k']]
        return [self.docs[i] for i in ids],time.perf_counter()-start
def messages(q,docs=()):
    rule='请简短回答，只输出所问的值。资料不足以确定时回答“资料不足”。'
    if docs:
        rule+='根据所给资料回答，能从资料得到答案时在末尾附上来源编号，如 [F0123456789]。'
        q='\n\n'.join(f"[{d['id']}] {d['text']}" for d in docs)+'\n\n问题：'+q
    return [dict(role='system',content=rule),dict(role='user',content=q)]
def prompt(tok,q,docs=()):
    return tok.apply_chat_template(messages(q,docs),tokenize=False,add_generation_prompt=True,enable_thinking=False)
def load():
    import torch
    from transformers import AutoTokenizer, Qwen3_5ForConditionalGeneration, BitsAndBytesConfig
    tok=AutoTokenizer.from_pretrained(MODEL)
    quant=BitsAndBytesConfig(load_in_4bit=True,bnb_4bit_quant_type='nf4',bnb_4bit_use_double_quant=True,bnb_4bit_compute_dtype=torch.bfloat16)
    model=Qwen3_5ForConditionalGeneration.from_pretrained(MODEL,quantization_config=quant,dtype=torch.bfloat16,device_map={'':0})
    return model,tok
if __name__=='__main__':
    build()
    search=Search()
    qs=[q for q in rows('val') if q['kind']=='domain']
    hits=sum(q['doc'] in [d['id'] for d in search.query(q['prompt'])[0]] for q in qs)
    print('validation source recall',hits,len(qs))
