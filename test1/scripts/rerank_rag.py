"""Cross-encoder experiment on a diversified shortlist from the fixed hybrid retriever."""
import json
from itertools import zip_longest

import numpy as np
import torch
from transformers import AutoModelForSequenceClassification, AutoTokenizer

from common import ROOT
from hybrid_rag import HybridSearch

MODEL = ROOT/'models/bge-reranker-base'
SETTINGS = ROOT/'configs/rerank_rag.json'


class RerankSearch(HybridSearch):
    def __init__(self):
        super().__init__()
        self.tok = AutoTokenizer.from_pretrained(MODEL)
        self.device = self.encoder.device
        self.cross = AutoModelForSequenceClassification.from_pretrained(MODEL).to(self.device).eval()
        if self.device == 'cuda':
            self.cross.half()

    def shortlist(self, parts, fused, size=50):
        routes = [fused, self.rank(parts,0.,0.,size), self.rank(parts,1.,0.,size)]
        result, seen = [], set()
        for triple in zip_longest(*routes):
            for i in triple:
                if i is not None and self.dedup[i] not in seen:
                    seen.add(self.dedup[i])
                    result.append(i)
                    if len(result) == size:
                        return result
        return result

    @torch.inference_mode()
    def logits(self, question, pool):
        scores = []
        for start in range(0,len(pool),16):
            docs = [self.docs[i] for i in pool[start:start+16]]
            batch = self.tok([question]*len(docs), [d['name']+'。'+d['content'] for d in docs],
                             padding=True, truncation=True, max_length=512, return_tensors='pt').to(self.device)
            scores.extend(self.cross(**batch).logits.reshape(-1).float().cpu().tolist())
        return np.array(scores)

    def search(self, question, k=3, hops=None):
        if not question.strip() or k<=0:
            return []
        limit = max(k,json.loads(SETTINGS.read_text())['pool'])
        parts = self.components(question,k=k)
        hop = self.settings['hop'] if hops is None else (0. if hops==1 else self.settings['hop'] or .06)
        fused = self.rank(parts,self.settings['dense_weight'],hop,max(50,limit))
        if not parts[3]:
            pool = self.shortlist(parts,fused,limit)
            order = np.argsort(-self.logits(question,pool),kind='stable')
            fused = [pool[i] for i in order]
        return [self.docs[i] for i in fused[:k]]
