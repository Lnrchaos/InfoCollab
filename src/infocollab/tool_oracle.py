from __future__ import annotations

import math
from collections import Counter
from typing import Dict, Iterable, List, Sequence, Set, Tuple

from .tokenization import tokenize
from .oracles import Oracle


class TfidfIndex:
    def __init__(self, documents: List[str]):
        self.docs_tokens: List[List[str]] = [tokenize(d) for d in documents]
        self.df: Dict[str, int] = {}
        self.N = len(self.docs_tokens)
        for toks in self.docs_tokens:
            for t in set(toks):
                self.df[t] = self.df.get(t, 0) + 1
        self.doc_tf: List[Counter] = [Counter(toks) for toks in self.docs_tokens]
        self.vocab: Set[str] = set()
        for toks in self.docs_tokens:
            self.vocab.update(toks)

    def idf(self, t: str) -> float:
        df = self.df.get(t, 0)
        return math.log((self.N + 1) / (df + 1)) + 1.0

    def score(self, query_tokens: List[str], doc_idx: int) -> float:
        tf = self.doc_tf[doc_idx]
        score = 0.0
        for t in query_tokens:
            score += (tf.get(t, 0) * self.idf(t))
        return score

    def topk(self, query: str, k: int = 3) -> List[int]:
        q = tokenize(query)
        scores = [(self.score(q, i), i) for i in range(self.N)]
        scores.sort(reverse=True)
        return [i for _, i in scores[:k]]


class ToolOracle(Oracle):
    def __init__(self, documents: List[str], k: int = 3, smoothing: float = 0.1):
        self.index = TfidfIndex(documents)
        self.k = k
        self.smoothing = smoothing

    def vocabulary(self) -> Set[str]:
        return set(self.index.vocab)

    def prob(self, next_token: str, context_tokens: Sequence[str]) -> float:
        # Retrieve relevant documents by current context
        query = " ".join(context_tokens[-64:])
        doc_idxs = self.index.topk(query, self.k)
        # Estimate probability of next token using smoothed frequency in top docs
        count = 0
        total = 0
        for i in doc_idxs:
            tf = self.index.doc_tf[i]
            count += tf.get(next_token, 0)
            total += sum(tf.values())
        if total == 0:
            return 1e-12
        vocab_size = max(1, len(self.index.vocab))
        p = (count + self.smoothing) / (total + self.smoothing * vocab_size)
        return max(1e-12, min(1.0, p))
