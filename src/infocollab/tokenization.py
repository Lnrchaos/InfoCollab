import re
from typing import List


_TOKEN_RE = re.compile(r"\w+|[^\w\s]", re.UNICODE)


def tokenize(text: str) -> List[str]:
    if not text:
        return []
    return _TOKEN_RE.findall(text.lower())


def detokenize(tokens: List[str]) -> str:
    if not tokens:
        return ""
    out = []
    prev_alnum = False
    for tok in tokens:
        is_alnum = tok.isalnum()
        if is_alnum and prev_alnum:
            out.append(" ")
        out.append(tok)
        prev_alnum = is_alnum
    return "".join(out)
