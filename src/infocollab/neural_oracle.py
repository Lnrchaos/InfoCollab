from __future__ import annotations

import math
from typing import Sequence, Set

import torch
import torch.nn.functional as F

from .data import Vocab, UNK, BOS
from .nn.model import TransformerLM
from .oracles import Oracle


class NeuralOracle(Oracle):
    def __init__(self, model: TransformerLM, vocab: Vocab, device: str = "cpu"):
        self.model = model
        self.vocab = vocab
        self.device = device
        self.unk_id = vocab.token_to_id.get(UNK)

    def vocabulary(self) -> Set[str]:
        return set(self.vocab.token_to_id.keys())

    def prob(self, next_token: str, context_tokens: Sequence[str]) -> float:
        # prepare context ids
        # include BOS if context is empty
        tokens = list(context_tokens[-self.model.cfg.context_length:])
        if not tokens:
            tokens = [BOS]
        ids = [self.vocab.token_to_id.get(t, self.unk_id) for t in tokens]
        x = torch.tensor(ids, dtype=torch.long, device=self.device).unsqueeze(0)
        logprobs = self.model.next_token_logprobs(x)  # (1, V)
        tid = self.vocab.token_to_id.get(next_token, self.unk_id)
        p = float(torch.exp(logprobs[0, tid]).item())
        # numerical safety
        return max(1e-12, min(1.0, p))
