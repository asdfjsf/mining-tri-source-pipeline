"""Evaluation metrics: recall@k, answer faithfulness, reference-answer F1.

Tokenisation is language-aware: CJK characters are single tokens, latin words
are whitespace-split lowercased tokens. This keeps zh/en mixed text comparable.
"""

from __future__ import annotations

import re

_CJK_RE = re.compile(r"[\u3400-\u4dbf\u4e00-\u9fff]")
_WORD_RE = re.compile(r"[a-z0-9]+(?:\.[0-9]+)?")

# Fixed template markers emitted by the answer synthesizer. Faithfulness is a
# content-grounding metric, so this boilerplate (which is ours, not the
# sources') is stripped before token comparison.
_BOILERPLATE_RE = re.compile(
    r"(针对|“|”|检索到以下最相关信息|共\s*\d+\s*条|按相关度排序|摘要|链接|未检索到相关内容"
    r"|请尝试更换关键词或放宽时间范围|近\s*\d+\s*天相关金属价格|数据来源|入库时间见各条目"
    r"|注|LME 为综合|3个月|延时价格|国内为对应主力合约结算口径|\[\d+\])"
)


def _content_tokens(text: str) -> list[str]:
    text = _BOILERPLATE_RE.sub(" ", text or "")
    return tokenize(text)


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
    """Fraction of answer *content* tokens grounded in the retrieved evidence.

    Template boilerplate is stripped from the answer side (see _BOILERPLATE_RE);
    evidence tokens are used as-is. Answers are extractive by construction,
    so this should be close to 1.0.
    """
    ans_toks = _content_tokens(answer)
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
