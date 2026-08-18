"""FastAPI service exposing /query over the tri-source vector store.

Run:  python -m uvicorn serve.app:app --host 0.0.0.0 --port 8000
"""

from __future__ import annotations

import logging
import time
from dataclasses import asdict
from pathlib import Path

from fastapi import FastAPI
from pydantic import BaseModel, Field

from pipeline.config import load_config, project_root
from pipeline.store import VectorStore
from serve.answer import synthesize
from serve.intent import parse_intent
from serve.retrieval import fetch_price_series, search

log = logging.getLogger(__name__)

_CFG = load_config()
_STORE: VectorStore | None = None


def get_store() -> VectorStore:
    global _STORE
    if _STORE is None:
        vcfg = _CFG.get("vector", {})
        _STORE = VectorStore(
            str(project_root() / _CFG.get("paths", {}).get("chroma_dir", "data/chroma")),
            vcfg.get("collection", "mining_tri_source"),
            vcfg,
        )
    return _STORE


app = FastAPI(
    title="Mining Tri-Source Query API",
    description=(
        "Natural-language QA over mining news + critical-mineral policy + metal "
        "prices. Retrieval-only (no LLM): intent parsing -> filtered vector "
        "search -> extractive, citation-grounded answers."
    ),
    version="0.1.0",
)


class QueryRequest(BaseModel):
    question: str = Field(..., min_length=1, examples=["近7天澳洲锂出口政策有何变化？"])
    top_k: int = Field(5, ge=1, le=20)


class QueryResponse(BaseModel):
    question: str
    intent: dict
    answer: str
    results: list[dict]
    elapsed_ms: int


@app.get("/health")
def health() -> dict:
    return {"status": "ok", "records": get_store().count()}


@app.get("/stats")
def stats() -> dict:
    store = get_store()
    return {"total": store.count(), "by_source": store.stats_by_source()}


@app.post("/query", response_model=QueryResponse)
def query(req: QueryRequest) -> QueryResponse:
    t0 = time.perf_counter()
    store = get_store()
    intent = parse_intent(req.question)
    results = search(store, req.question, intent, top_k=req.top_k)

    price_rows = None
    if intent.commodity and intent.source in (None, "price"):
        price_rows = fetch_price_series(store, intent)
        if intent.days:
            from serve.intent import window_start_ts

            ts = window_start_ts(intent.days, intent.explicit_date)
            if ts is not None:
                price_rows = [r for r in price_rows if r.get("published_ts", 0) >= ts]

    answer = synthesize(intent, results, price_rows)
    elapsed_ms = int((time.perf_counter() - t0) * 1000)
    return QueryResponse(
        question=req.question,
        intent=asdict(intent),
        answer=answer,
        results=[{k: v for k, v in r.items() if k != "metadata"} for r in results],
        elapsed_ms=elapsed_ms,
    )


if __name__ == "__main__":
    import uvicorn

    uvicorn.run("serve.app:app", host="0.0.0.0", port=8000, reload=False)
