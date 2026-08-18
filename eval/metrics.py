"""Evaluation metrics: recall@k, answer faithfulness, reference-answer F1.

Tokenisation is language-aware: CJK characters are single tokens, latin words
are whitespace-split lowercased tokens. This keeps zh/en mixed text comparable.
"""

from __future__ import annotations

import re

_CJK_RE = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff]")
_WORD_RE = re.compile(r"[a-z0-9]+(?:\.[0-9]+)?")


def tokenize(text: str) -> list[str]:
    text = (text or "").lower()
    toks = _WORD_RE.findall(text)
    toks.extend(ch for ch in text if _CJK_RE.match(ch))
    return toks


def _prf(pred_toks: list[str], ref_toks: list[str]) -> tuple[float, float, float]:
    if not pred_toks or not ref_toks:
        return 0.0, 0.0, 0.0
    from collections import Counter

    pc, rc = Counter(pred_toks), Counter(ref_toks)
    overlap = sum((pc & rc).values())
    p = overlap / len(pred_toks)
    r = overlap / len(ref_toks)
    f1 = 2 * p * r / (p + r) if (p + r) else 0.0
    return p, r, f1


def recall_at_k(retrieved_ids: list[str], evidence_ids: list[str], k: int = 5) -> float:
    """1.0 if any ground-truth evidence id appears in the top-k retrieved."""
    topk = set(retrieved_ids[:k])
    return 1.0 if topk & set(evidence_ids) else 0.0


def faithfulness(answer: str, evidences: list[str]) -> float:
    """Fraction of answer tokens grounded in the retrieved evidence texts.

    Answers are extractive by construction, so this should be close to 1.0;
    template boilerplate (labels like '摘要：') is the only non-evidence part.
    """
    ans_toks = tokenize(answer)
    ev_toks = set()
    for ev in evidences:
        ev_toks.update(tokenize(ev))
    if not ans_toks:
        return 0.0
    grounded = sum(1 for t in ans_toks if t in ev_toks)
    return grounded / len(ans_toks)


def answer_f1(answer: str, reference: str) -> float:
    _, _, f1 = _prf(tokenize(answer), tokenize(reference))
    return f1
