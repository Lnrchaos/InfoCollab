from __future__ import annotations

import math
from typing import Dict, Iterable, List, Sequence, Tuple, Set

from .oracles import Oracle, UniformOracle
from .tokenization import tokenize


def code_length_bits(tokens: Sequence[str], oracle: Oracle) -> Tuple[float, List[float]]:
    total = 0.0
    per_token: List[float] = []
    context: List[str] = []
    for tok in tokens:
        p = oracle.prob(tok, context)
        bits = -math.log(p, 2)
        total += bits
        per_token.append(bits)
        context.append(tok)
    return total, per_token


def build_uniform_baseline_vocab(*vocabularies: Iterable[str]) -> Set[str]:
    vocab: Set[str] = set()
    for v in vocabularies:
        vocab.update(v)
    if not vocab:
        vocab = {"<unk>"}
    return vocab


def coalition_value_bits_saved(
    tokens: Sequence[str], coalition_oracle: Oracle, baseline_oracle: Oracle
) -> float:
    base_total, _ = code_length_bits(tokens, baseline_oracle)
    coal_total, _ = code_length_bits(tokens, coalition_oracle)
    return max(0.0, base_total - coal_total)


def per_token_bits_saved(
    tokens: Sequence[str], oracle: Oracle, baseline_oracle: Oracle
) -> List[float]:
    _, base = code_length_bits(tokens, baseline_oracle)
    _, coal = code_length_bits(tokens, oracle)
    return [max(0.0, b - c) for b, c in zip(base, coal)]
