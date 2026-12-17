"""BM25 and BGE cosine retrieval over the versioned NPC/STARD collection."""
import json
import re
from collections import Counter, defaultdict

import faiss
import jieba
import joblib
import numpy as np
import torch
from sklearn.feature_extraction.text import CountVectorizer
from transformers import AutoModel, AutoTokenizer
from common import ROOT
from npc_rag import ARTICLE, CITATION, MIXED, SNAPSHOT, arabic, key

MODEL = ROOT/'models/bge-small-zh-v1.5'
INDEX = ROOT/'indexes/npc_stard_hybrid.joblib'
CONFIG = ROOT/'configs/hybrid_rag.json'
PREFIX = '为这个句子生成表示以用于检索相关文章：'
TITLE_REF = re.compile(r'《([^》]+)》\s*('+ARTICLE+')')
LOCAL_REF = re.compile(r'本法('+ARTICLE+')')
PART = re.compile(r'[\u3400-\u9fff]+|[a-z0-9]+')
jieba.setLogLevel(30)


def tokens(text):
    result = []
    for word in PART.findall(text.lower()):
        result.extend(jieba.lcut(word, HMM=False))
        result.extend('~'+word[i:i+2] for i in range(len(word)-1))
    return result


class Encoder:
    def __init__(self):
        self.device = 'cuda' if torch.cuda.is_available() else 'cpu'
        self.tok = AutoTokenizer.from_pretrained(MODEL)
        self.model = AutoModel.from_pretrained(MODEL).to(self.device).eval()
        if self.device == 'cuda':
            self.model.half()

    @torch.inference_mode()
    def vectors(self, texts):
        batch = self.tok(texts, truncation=True, padding=True, max_length=512, return_tensors='pt').to(self.device)
        cls = self.model(**batch).last_hidden_state[:,0].float()
        return torch.nn.functional.normalize(cls,dim=1).cpu().numpy()


def build():
    docs, _, _postings = joblib.load(MIXED)
    del _postings
    texts = [d['name']+'。'+d['content'] for d in docs]
    encoder = Encoder()
    vectors = np.empty((len(texts),encoder.model.config.hidden_size),np.float32)
    order = np.argsort([len(t) for t in texts])
    for start in range(0,len(texts),96):
        ids = order[start:start+96]
        vectors[ids] = encoder.vectors([texts[i] for i in ids])
    dense = faiss.IndexFlatIP(vectors.shape[1])
    dense.add(vectors)
    print('encoded',dense.ntotal,flush=True)
    cv = CountVectorizer(analyzer=tokens,min_df=1,dtype=np.float32)
    counts = cv.fit_transform(texts).tocsr()
    lengths = np.asarray(counts.sum(axis=1)).ravel()
    freq = np.bincount(counts.indices,minlength=counts.shape[1])
    idf = np.log1p((len(docs)-freq+0.5)/(freq+0.5))
    k1,b = 1.2,0.75
    norm = k1*(1-b+b*lengths/lengths.mean())
    counts.data *= (1+k1)*idf[counts.indices]/(counts.data+np.repeat(norm,np.diff(counts.indptr)))
    # Persist a vocabulary only, avoiding pickling a __main__ analyzer.
    tmp = INDEX.with_suffix('.tmp')
    joblib.dump((docs,cv.vocabulary_,counts.T.tocsr(),faiss.serialize_index(dense)),tmp)
    tmp.replace(INDEX)
    print('indexed',len(docs),'documents',len(cv.vocabulary_),'terms',flush=True)


def normalize(scores, primary):
    low,high = scores[primary].min(),scores[primary].max()
    return np.clip((scores-low)/max(float(high-low),1e-8),0.,1.)


class HybridSearch:
    def __init__(self):
        self.docs,self.vocab,self.postings,serialized = joblib.load(INDEX)
        self.index = faiss.deserialize_index(serialized)
        self.encoder = Encoder()
        self.settings = json.loads(CONFIG.read_text()) if CONFIG.exists() else dict(dense_weight=.6,hop=0.)
        self.names = [key(d['name']) for d in self.docs]
        self.laws = [key(d.get('title') or re.sub(ARTICLE+'$','',d['name'])) for d in self.docs]
        self.articles = defaultdict(list)
        self.dedup = []
        self.references = []
        for i,d in enumerate(self.docs):
            is_article = re.search(ARTICLE+'$',self.names[i])
            if is_article:
                self.articles[is_article[0]].append(i)
            self.dedup.append(self.names[i] if is_article else str(d['id']))
            cited = [key(law+art) for law,art in TITLE_REF.findall(d['content'])]
            cited.extend(self.laws[i]+art for art in LOCAL_REF.findall(d['content']))
            self.references.append(set(cited))
        self.by_name = defaultdict(list)
        for i,n in enumerate(self.names):
            self.by_name[n].append(i)

    def components(self,q,vector=None,k=3):
        q = re.sub(r'(?<=第)[0-9]+(?=条)|(?<=之)[0-9]+',arabic,q)
        limit = min(max(256,k*4),len(self.docs))
        terms = {self.vocab[t] for t in tokens(q) if t in self.vocab}
        bm = np.asarray(self.postings[list(terms)].sum(axis=0)).ravel() if terms else np.zeros(len(self.docs),np.float32)
        lexical_ids = np.argpartition(-bm,limit-1)[:limit]
        if vector is None:
            vector = self.encoder.vectors([PREFIX+q])[0]
        sims, dense_ids = self.index.search(vector.reshape(1,-1),limit)
        direct = []
        query_key = key(q)
        for article in CITATION.findall(q):
            direct.extend(i for i in self.articles[article] if self.laws[i] and self.laws[i] in query_key)
        union = set(lexical_ids) | set(dense_ids[0]) | set(direct)
        primary_ids = union.copy()
        # Follow links written in first-pass texts; score every added target against the original query.
        for i in list(lexical_ids[np.argsort(-bm[lexical_ids])[:6]])+list(dense_ids[0,:6]):
            for name in self.references[i]:
                union.update(self.by_name.get(name,()))
        ids = np.array(sorted(union),dtype=np.int64)
        vecs = self.index.reconstruct_batch(ids)
        primary = np.array([i in primary_ids for i in ids])
        sims = np.einsum("ij,j->i",vecs,vector)
        return ids,normalize(bm[ids],primary),normalize(sims,primary),set(direct),q,primary

    def rank(self, parts, dense_weight, hop, k=3):
        ids,lex,dense,direct,q,primary = parts
        score = (1-dense_weight)*lex+dense_weight*dense
        if hop:
            # From first-pass articles to their parent law and explicit references, then back to candidates.
            laws,refs = Counter(),Counter()
            for pos in np.argsort(-np.where(primary,score,-np.inf),kind='stable')[:6]:
                i=ids[pos]
                laws[self.laws[i]] += float(score[pos])
                for name in self.references[i]:
                    refs[name] += float(score[pos])
            peak=max(laws.values(),default=1.)
            score += hop*np.array([max(laws[self.laws[i]]/peak,min(1.,refs[self.names[i]])) for i in ids])
        else:
            score[~primary] = -np.inf
        if direct:
            for pos,i in enumerate(ids):
                if i not in direct:
                    score[pos]=-np.inf
                    continue
                d=self.docs[i]
                if d.get('published','')[:4] and d['published'][:4] in q:
                    score[pos]+=3
                if d['source']!='STARD':
                    score[pos]+=1
                if d.get('title')=='中华人民共和国刑法' and '2020' not in q:
                    score[pos]-=2
        result,seen=[],set()
        for pos in np.argsort(-score,kind='stable'):
            i=ids[pos]
            if not np.isfinite(score[pos]):
                break
            if self.dedup[i] not in seen:
                seen.add(self.dedup[i])
                result.append(i)
                if len(result)==k:
                    break
        return result

    def search(self,question,k=3,hops=None):
        if not question.strip() or k<=0:
            return []
        weight = self.settings['dense_weight']
        hop = self.settings['hop']
        if hops == 1:
            hop = 0.
        elif hops == 2:
            hop = hop or .06
        elif hops is not None:
            raise ValueError('hops must be 1 or 2')
        return [self.docs[i] for i in self.rank(self.components(question,k=k),weight,hop,k)]


if __name__=='__main__':
    build()
