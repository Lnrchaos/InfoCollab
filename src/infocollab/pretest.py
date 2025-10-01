from __future__ import annotations

from typing import List

from .tokenization import tokenize


def load_knowledge_file(path: str) -> List[str]:
    with open(path, "r", encoding="utf-8") as f:
        text = f.read()
    return tokenize(text)
