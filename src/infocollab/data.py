from __future__ import annotations

import json
from dataclasses import dataclass
from typing import Dict, Iterable, List, Sequence, Tuple

import numpy as np

from .tokenization import tokenize


PAD = "<pad>"
UNK = "<unk>"
BOS = "<bos>"
EOS = "<eos>"


@dataclass
class Vocab:
    token_to_id: Dict[str, int]
    id_to_token: List[str]

    @classmethod
    def build(cls, corpora: Iterable[str], min_freq: int = 1) -> "Vocab":
        counter: Dict[str, int] = {}
        for text in corpora:
            for tok in tokenize(text):
                counter[tok] = counter.get(tok, 0) + 1
        specials = [PAD, UNK, BOS, EOS]
        tokens = [t for t, c in sorted(counter.items(), key=lambda x: (-x[1], x[0])) if c >= min_freq]
        id_to_token = specials + tokens
        token_to_id = {t: i for i, t in enumerate(id_to_token)}
        return cls(token_to_id, id_to_token)

    def __len__(self) -> int:
        return len(self.id_to_token)

    def encode(self, tokens: Sequence[str]) -> List[int]:
        return [self.token_to_id.get(t, self.token_to_id[UNK]) for t in tokens]

    def decode(self, ids: Sequence[int]) -> List[str]:
        return [self.id_to_token[i] for i in ids]

    def save(self, path: str) -> None:
        with open(path, "w", encoding="utf-8") as f:
            json.dump({"itos": self.id_to_token}, f)

    @classmethod
    def load(cls, path: str) -> "Vocab":
        with open(path, "r", encoding="utf-8") as f:
            data = json.load(f)
        itos = data["itos"]
        stoi = {t: i for i, t in enumerate(itos)}
        return cls(stoi, itos)


def build_training_sequence(texts: List[str]) -> List[int]:
    tokens: List[str] = []
    for t in texts:
        toks = tokenize(t)
        if not toks:
            continue
        tokens.extend([BOS] + toks + [EOS])
    return tokens


def make_blocks(token_ids: List[int], context_length: int) -> Tuple[np.ndarray, np.ndarray]:
    X: List[List[int]] = []
    Y: List[List[int]] = []
    for i in range(0, len(token_ids) - 1 - context_length):
        x = token_ids[i : i + context_length]
        y = token_ids[i + 1 : i + 1 + context_length]
        X.append(x)
        Y.append(y)
    if not X:
        return np.empty((0, context_length), dtype=np.int64), np.empty((0, context_length), dtype=np.int64)
    return np.array(X, dtype=np.int64), np.array(Y, dtype=np.int64)
