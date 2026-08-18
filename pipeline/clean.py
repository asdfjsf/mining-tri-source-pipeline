"""Text normalisation applied before dedup + embedding.

Kept deliberately dependency-light and deterministic so it is unit-testable.
"""

from __future__ import annotations

import re
import unicodedata

_WS_RE = re.compile(r"[ \t\u00a0\u3000]+")
_NL_RE = re.compile(r"\n{3,}")
_BOILERPLATE = [
    "版权",
    "copyright",
    "all rights reserved",
    "免责声明",
    "相关阅读",
    "推荐阅读",
    "凡本网注明",
    "扫描二维码下载",
    "点击阅读全文",
]


def normalize_ws(text: str) -> str:
    text = unicodedata.normalize("NFKC", text or "")
    text = _WS_RE.sub(" ", text)
    text = _NL_RE.sub("\n\n", text)
    return text.strip()


def strip_boilerplate(text: str) -> str:
    kept = []
    for line in text.splitlines():
        low = line.strip().lower()
        if not low:
            continue
        if any(bp in low for bp in _BOILERPLATE):
            continue
        kept.append(line.strip())
    return "\n".join(kept)


def truncate(text: str, max_chars: int) -> str:
    text = text or ""
    if len(text) <= max_chars:
        return text
    return text[:max_chars].rstrip() + "…"


def clean_article_text(text: str, max_chars: int = 6000) -> str:
    return truncate(strip_boilerplate(normalize_ws(text)), max_chars)


def clean_title(title: str) -> str:
    title = normalize_ws(title)
    # strip trailing source suffixes such as " - Mining.com" (EN, spaced separators)
    title = re.sub(r"\s+[-–—|]\s+[^-|]{2,40}$", "", title)
    # and "_自然资源部" style suffixes (CN, no surrounding spaces)
    title = re.sub(r"[_|｜][\u4e00-\u9fffA-Za-z0-9]{2,20}$", "", title)
    return title.strip()
