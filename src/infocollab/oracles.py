from __future__ import annotations

import math
from collections import Counter, defaultdict
from typing import Dict, Iterable, List, Sequence, Tuple, Set

from .tokenization import tokenize


class Oracle:
    def prob(self, next_token: str, context_tokens: Sequence[str]) -> float:
        raise NotImplementedError

    def vocabulary(self) -> Set[str]:
        raise NotImplementedError


class UniformOracle(Oracle):
    def __init__(self, vocab: Iterable[str]):
        vocab_set = set(vocab)
        if not vocab_set:
            vocab_set = {"<unk>"}
        self._vocab = vocab_set
        self._p = 1.0 / float(len(self._vocab))

    def prob(self, next_token: str, context_tokens: Sequence[str]) -> float:
        return self._p if next_token in self._vocab else 1.0 / (float(len(self._vocab)) + 1.0)

    def vocabulary(self) -> Set[str]:
        return self._vocab


class NGramOracle(Oracle):
    def __init__(self, n: int = 3, alpha: float = 0.5):
        if n < 1:
            raise ValueError("n must be >= 1")
        self.n = n
        self.alpha = alpha
        self.order_ngram_counts: Dict[int, Counter] = {k: Counter() for k in range(1, n + 1)}
        self.order_context_counts: Dict[int, Counter] = {k: Counter() for k in range(1, n + 1)}
        self._vocab: Set[str] = set()
        self._total_unigrams: int = 0

    def fit_from_text(self, text: str) -> "NGramOracle":
        return self.fit_from_tokens(tokenize(text))

    def fit_from_tokens(self, tokens: List[str]) -> "NGramOracle":
        if not tokens:
            return self
        self._vocab.update(tokens)
        self._total_unigrams += len(tokens)
        for order in range(1, self.n + 1):
            context_len = order - 1
            if len(tokens) <= context_len:
                continue
            for i in range(context_len, len(tokens)):
                context = tuple(tokens[i - context_len : i]) if context_len > 0 else tuple()
                token = tokens[i]
                self.order_ngram_counts[order][context + (token,)] += 1
                self.order_context_counts[order][context] += 1
        return self

    def vocabulary(self) -> Set[str]:
        return set(self._vocab)

    def _order_prob(self, order: int, context_tokens: Sequence[str], next_token: str) -> float:
        context_len = order - 1
        context = tuple(context_tokens[-context_len:]) if context_len > 0 else tuple()
        ngram_key = context + (next_token,)
        count = float(self.order_ngram_counts[order].get(ngram_key, 0))
        context_count = float(self.order_context_counts[order].get(context, 0))
        vocab_size = max(1, len(self._vocab))
        numerator = count + self.alpha
        denominator = context_count + self.alpha * float(vocab_size)
        if denominator <= 0.0:
            return 1.0 / float(vocab_size)
        return numerator / denominator

    def prob(self, next_token: str, context_tokens: Sequence[str]) -> float:
        # Linear interpolation across orders 1..n
        if not self._vocab:
            return 1e-12
        weights: List[float] = []
        probs: List[float] = []
        context_len = len(context_tokens)
        for order in range(1, self.n + 1):
            # Weight more heavily higher orders when there is enough context
            if context_len >= (order - 1):
                weight = order  # simple increasing weights
                weights.append(float(weight))
                probs.append(self._order_prob(order, context_tokens, next_token))
        if not weights:
            return 1.0 / float(len(self._vocab))
        weight_sum = sum(weights)
        mix = 0.0
        for w, p in zip(weights, probs):
            mix += (w / weight_sum) * p
        return max(1e-12, min(1.0, mix))


class MixtureOracle(Oracle):
    def __init__(self, oracles: List[Oracle], weights: List[float] | None = None):
        if not oracles:
            raise ValueError("MixtureOracle requires at least one oracle")
        self.oracles = list(oracles)
        if weights is None:
            self.weights = [1.0] * len(oracles)
        else:
            if len(weights) != len(oracles):
                raise ValueError("weights length must match oracles length")
            self.weights = list(weights)
        wsum = float(sum(self.weights))
        if wsum <= 0.0:
            self.weights = [1.0] * len(oracles)
            wsum = float(len(oracles))
        self.weights = [w / wsum for w in self.weights]

    def vocabulary(self) -> Set[str]:
        vocab: Set[str] = set()
        for o in self.oracles:
            vocab.update(o.vocabulary())
        return vocab

    def prob(self, next_token: str, context_tokens: Sequence[str]) -> float:
        p = 0.0
        for w, o in zip(self.weights, self.oracles):
            p += w * o.prob(next_token, context_tokens)
        return max(1e-12, min(1.0, p))
