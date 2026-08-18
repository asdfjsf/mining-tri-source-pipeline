"""Retrieval: intent -> Chroma filtered vector search + keyword rerank."""

from __future__ import annotations

from typing import Any

from pipeline.store import VectorStore

from .intent import Intent, window_start_ts


def build_where(intent: Intent) -> dict | None:
    conds: list[dict] = []
    if intent.source:
        conds.append({"source": intent.source})
    if intent.commodity and intent.commodity != "rare earth":
        conds.append({"commodity": intent.commodity})
    if intent.market:
        conds.append({"market": intent.market})
    ts = window_start_ts(intent.days, intent.explicit_date)
    if ts is not None:
        conds.append({"published_ts": {"$gte": ts}})
    if not conds:
        return None
    if len(conds) == 1:
        return conds[0]
    return {"$and": conds}


def search(store: VectorStore, question: str, intent: Intent, top_k: int = 5) -> list[dict[str, Any]]:
    """Vector search scoped by the parsed intent, with a small keyword boost."""
    where = build_where(intent)
    try:
        hits = store.query(question, n_results=top_k * 2, where=where)
    except Exception:
        # an over-strict filter can match nothing; relax once and retry
        hits = store.query(question, n_results=top_k * 2)

    ql = question.lower()
    scored = []
    for h in hits:
        doc = (h.get("document") or "").lower()
        meta = h.get("metadata") or {}
        boost = 0.0
        for kw in intent.keywords:
            if kw.lower() in doc or kw.lower() in str(meta.get("title", "")).lower():
                boost += 0.03
        # commodity words in the question should also favour matching series
        if intent.commodity and intent.commodity in doc:
            boost += 0.02
        scored.append((h["distance"] - boost, h))
    scored.sort(key=lambda x: x[0])
    out = []
    for score, h in scored[:top_k]:
        meta = h.get("metadata") or {}
        out.append(
            {
                "id": h["id"],
                "score": round(1.0 - max(score, 0.0), 4),  # cosine distance -> similarity-ish
                "title": meta.get("title", ""),
                "url": meta.get("url", ""),
                "source": meta.get("source", ""),
                "source_site": meta.get("source_site", ""),
                "published_at": meta.get("published_at", ""),
                "snippet": (h.get("document") or "")[:280],
                "metadata": meta,
            }
        )
    return out


def fetch_price_series(store: VectorStore, intent: Intent, limit: int = 400) -> list[dict]:
    """Direct metadata fetch of a price series, newest first (for aggregation)."""
    conds: list[dict] = [{"source": "price"}]
    if intent.commodity and intent.commodity != "rare earth":
        conds.append({"commodity": intent.commodity})
    if intent.market:
        conds.append({"market": intent.market})
    where = conds[0] if len(conds) == 1 else {"$and": conds}
    try:
        res = store.col.get(where=where, include=["metadatas"])
    except Exception:
        return []
    rows = []
    for _id, meta in zip(res["ids"], res["metadatas"]):
        rows.append({"id": _id, **(meta or {})})
    rows.sort(key=lambda r: (r.get("published_ts", 0), r.get("market", "")), reverse=True)
    return rows[:limit]
