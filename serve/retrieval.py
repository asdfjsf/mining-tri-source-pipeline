"""Retrieval: intent parsing -> hybrid structured + vector search.

Two retrieval lanes are merged:

1. **Structured lane** — price questions are answered primarily from the
   metadata tables (exact series/date filtering, newest first). "Latest bar"
   semantics cannot be learned by embeddings (every bar looks alike), so the
   newest matching bars are injected ahead of vector hits.
2. **Vector lane** — semantic search with intent-derived SQL filters and a
   small keyword rerank boost (澳洲 / 出口 / 罢工 ...).

Commodity/market words act as HARD filters only for price queries; for
news/policy questions they are rerank boosts (news records carry no
commodity field, so hard-filtering would drop every article).
"""

from __future__ import annotations

from typing import Any

from pipeline.store import VectorStore

from .intent import Intent, window_start_ts

_COMMODITY_TERMS = {
    "copper": ["copper", "铜"],
    "zinc": ["zinc", "锌"],
    "nickel": ["nickel", "镍"],
    "lithium": ["lithium", "锂"],
    "iron ore": ["iron ore", "铁矿"],
    "rare earth": ["rare earth", "稀土"],
}


def build_where(intent: Intent) -> dict | None:
    conds: list[dict] = []
    if intent.source:
        conds.append({"source": intent.source})
    if intent.source == "price":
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


def _row_to_result(row: dict, score: float) -> dict:
    meta = {k: v for k, v in row.items() if k != "document"}
    return {
        "id": row.get("id", ""),
        "score": score,
        "title": meta.get("title", ""),
        "url": meta.get("url", ""),
        "source": meta.get("source", ""),
        "source_site": meta.get("source_site", ""),
        "published_at": meta.get("published_at", ""),
        "snippet": (row.get("document") or meta.get("title", ""))[:280],
        "metadata": meta,
    }


def _price_lane(store: VectorStore, intent: Intent, top_k: int) -> list[dict]:
    """Newest-first structured fetch, only for explicit price intents.

    Ambiguous queries that mention a commodity but no price keyword are left
    to the vector lane — otherwise price bars (which all look alike) would
    crowd genuine news/policy evidence out of the top-k.
    """
    if intent.source != "price":
        return []
    rows = fetch_price_series(store, intent)
    ts = window_start_ts(intent.days, intent.explicit_date)
    if ts is not None:
        rows = [r for r in rows if (r.get("published_ts") or 0) >= ts]
    return [_row_to_result(r, 0.999 - i * 0.0001) for i, r in enumerate(rows[:top_k])]


def search(store: VectorStore, question: str, intent: Intent, top_k: int = 5) -> list[dict[str, Any]]:
    """Hybrid search: structured price lane + filtered vector lane."""
    out: list[dict] = []
    seen: set[str] = set()

    for r in _price_lane(store, intent, top_k):
        if r["id"] not in seen:
            seen.add(r["id"])
            out.append(r)

    where = build_where(intent)
    try:
        hits = store.query(question, n_results=top_k * 2, where=where)
    except Exception:
        # an over-strict filter can match nothing; relax once and retry
        hits = store.query(question, n_results=top_k * 2)

    scored = []
    for h in hits:
        if h["id"] in seen:
            continue
        doc = (h.get("document") or "").lower()
        meta = h.get("metadata") or {}
        title = str(meta.get("title", "")).lower()
        boost = 0.0
        for kw in intent.keywords:
            if kw.lower() in doc or kw.lower() in title:
                boost += 0.03
        if intent.commodity:
            for term in _COMMODITY_TERMS.get(intent.commodity, [intent.commodity]):
                if term in title:
                    boost += 0.08
                elif term in doc:
                    boost += 0.03
        if intent.market and str(meta.get("market", "")).lower() == intent.market.lower():
            boost += 0.02
        scored.append((h["distance"] - boost, h))
    scored.sort(key=lambda x: x[0])

    for score, h in scored:
        if len(out) >= top_k:
            break
        meta = h.get("metadata") or {}
        out.append(
            {
                "id": h["id"],
                "score": round(1.0 - max(score, 0.0), 4),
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
        rows = store.get_rows(where=where, limit=limit)
    except Exception:
        return []
    rows.sort(key=lambda r: (r.get("published_ts", 0), r.get("market", "")), reverse=True)
    return rows[:limit]
