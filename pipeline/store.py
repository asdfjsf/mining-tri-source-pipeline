"""ChromaDB persistent vector store + raw JSONL archive.

Design decisions
----------------
* One collection for all three sources; filtering by ``source`` /
  ``commodity`` / ``published_ts`` happens through Chroma metadata ``where``.
* ``upsert`` keyed by the deterministic record id makes ingestion idempotent:
  re-running never duplicates.
* Every run also appends the raw records to ``data/raw/*.jsonl`` as an audit
  trail and offline replay source.
"""

from __future__ import annotations

import json
import logging
from datetime import datetime, timezone
from pathlib import Path

import chromadb

from .embed import FastEmbedFunction
from .models import Record

log = logging.getLogger(__name__)


class VectorStore:
    def __init__(self, chroma_dir: str, collection: str, embed_cfg: dict) -> None:
        Path(chroma_dir).mkdir(parents=True, exist_ok=True)
        self.client = chromadb.PersistentClient(path=chroma_dir)
        self.ef = FastEmbedFunction(
            embed_cfg["model"], embed_cfg.get("hf_mirror", "https://hf-mirror.com"),
            int(embed_cfg.get("batch_size", 64)),
        )
        self.col = self.client.get_or_create_collection(
            name=collection,
            metadata={"hnsw:space": "cosine", "embedding_model": embed_cfg["model"]},
        )

    def upsert(self, records: list[Record], batch_size: int = 64) -> int:
        if not records:
            return 0
        written = 0
        for i in range(0, len(records), batch_size):
            chunk = records[i : i + batch_size]
            texts = [r.embedding_text() for r in chunk]
            log.info("[store] embedding batch %d-%d / %d", i, i + len(chunk), len(records))
            vectors = self.ef(texts)
            self.col.upsert(
                ids=[r.id for r in chunk],
                documents=texts,
                embeddings=vectors,
                metadatas=[r.search_metadata() for r in chunk],
            )
            written += len(chunk)
        return written

    def query(
        self,
        text: str,
        n_results: int = 5,
        where: dict | None = None,
    ) -> list[dict]:
        res = self.col.query(
            query_texts=[text],
            n_results=n_results,
            where=where,
            include=["documents", "metadatas", "distances"],
        )
        out = []
        ids = res.get("ids", [[]])[0]
        docs = res.get("documents", [[]])[0]
        metas = res.get("metadatas", [[]])[0]
        dists = res.get("distances", [[]])[0]
        for _id, doc, meta, dist in zip(ids, docs, metas, dists):
            out.append({"id": _id, "document": doc, "metadata": meta, "distance": dist})
        return out

    def count(self) -> int:
        return self.col.count()

    def stats_by_source(self) -> dict[str, int]:
        out: dict[str, int] = {}
        for kind in ("news", "policy", "price"):
            try:
                res = self.col.get(where={"source": kind}, include=[])
                out[kind] = len(res["ids"])
            except Exception:  # noqa: BLE001
                out[kind] = 0
        return out


def archive_records(records: list[Record], data_dir: str, tag: str) -> Path:
    raw_dir = Path(data_dir) / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    path = raw_dir / f"{tag}_{stamp}.jsonl"
    with open(path, "w", encoding="utf-8") as fh:
        for r in records:
            fh.write(json.dumps(r.model_dump(), ensure_ascii=False) + "\n")
    return path
