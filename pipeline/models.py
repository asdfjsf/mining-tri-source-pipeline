"""Canonical record schema shared by all collectors.

A single flat schema keeps the downstream vector store and the /query API
simple, while the ``meta`` dict carries source-specific attributes
(e.g. price numeric fields).
"""

from __future__ import annotations

import hashlib
from datetime import datetime, timezone
from typing import Any, Literal

from pydantic import BaseModel, Field, field_validator

SourceKind = Literal["news", "policy", "price"]


def utcnow_iso() -> str:
    return datetime.now(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")


class Record(BaseModel):
    """One ingested item (article, policy document or price bar)."""

    id: str = ""
    source: SourceKind
    source_site: str  # e.g. mining.com / regcc.cn / eastmoney
    url: str
    title: str
    content: str = ""  # article body or price bar summary text
    published_at: str = ""  # ISO-8601 UTC
    collected_at: str = Field(default_factory=utcnow_iso)
    lang: str = "zh"
    meta: dict[str, Any] = Field(default_factory=dict)

    @field_validator("source")
    @classmethod
    def _check_source(cls, v: str) -> str:
        if v not in ("news", "policy", "price"):
            raise ValueError(f"invalid source kind: {v}")
        return v

    def ensure_id(self) -> "Record":
        """Deterministic primary key: sha1 over source_site + url (+date for price bars)."""
        if not self.id:
            key = f"{self.source_site}|{self.url}"
            if self.source == "price":
                key += f"|{self.meta.get('date', '')}|{self.meta.get('series', '')}"
            self.id = hashlib.sha1(key.encode("utf-8")).hexdigest()
        return self

    def embedding_text(self) -> str:
        """Text that gets embedded. Price bars are rendered as rich natural-language
        sentences so they can be hit by queries like '最近铜价走势'."""
        if self.source == "price":
            m = self.meta
            return (
                f"{m.get('date', '')} {m.get('market', '')} {self.title} "
                f"{m.get('name_cn', '')} 收盘价 {m.get('close', '')} {m.get('unit', '')} "
                f"{self.content}"
            )
        parts = [self.title]
        if self.content:
            parts.append(self.content[:1200])
        return "\n".join(parts)

    def search_metadata(self) -> dict[str, Any]:
        """Flat metadata stored alongside the vector (used for filtering)."""
        md: dict[str, Any] = {
            "source": self.source,
            "source_site": self.source_site,
            "title": self.title[:500],
            "url": self.url,
            "published_at": self.published_at,
            "published_ts": _to_ts(self.published_at),
            "lang": self.lang,
        }
        if self.source == "price":
            md["commodity"] = self.meta.get("commodity", "")
            md["market"] = self.meta.get("market", "")
            md["close"] = float(self.meta.get("close", 0) or 0)
            md["unit"] = self.meta.get("unit", "")
        return md


def _to_ts(iso: str) -> float:
    if not iso:
        return 0.0
    try:
        dt = datetime.fromisoformat(iso.replace("Z", "+00:00"))
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.timestamp()
    except ValueError:
        return 0.0
