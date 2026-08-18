"""Vector store: FAISS cosine index + SQLite metadata.

Why this stack (see DATA_NOTES.md §6): ChromaDB's rust core segfaulted
repeatedly on Windows in our environment, so the store is built from two
battle-tested components with prebuilt wheels:

* SQLite — record metadata, filtering (``where`` compiler), idempotent upsert
* FAISS  — IndexFlatIP over L2-normalised vectors == exact cosine similarity

At this corpus size (~10^3 docs) exact search is fast (<10ms) and removes
any ANN recall loss from evaluation. The store is a single directory:

    data/store/store.db      SQLite metadata + documents
    data/store/store.faiss   FAISS index (row order == SQLite rowid order)
"""

from __future__ import annotations

import logging
import sqlite3
import threading
from pathlib import Path

import numpy as np

from .embed import FastEmbedFunction
from .models import Record

log = logging.getLogger(__name__)

_SCHEMA = """
CREATE TABLE IF NOT EXISTS records (
    id            TEXT PRIMARY KEY,
    source        TEXT,
    source_site   TEXT,
    title         TEXT,
    url           TEXT,
    published_at  TEXT,
    published_ts  REAL,
    lang          TEXT,
    commodity     TEXT,
    market        TEXT,
    close         REAL,
    unit          TEXT,
    document      TEXT,
    vector        BLOB
);
CREATE INDEX IF NOT EXISTS idx_source ON records(source);
CREATE INDEX IF NOT EXISTS idx_commodity ON records(commodity);
"""

_COLUMNS = {
    "source", "source_site", "title", "url", "published_at",
    "published_ts", "lang", "commodity", "market", "close", "unit",
}


def _compile_where(where: dict | None) -> tuple[str, list]:
    """Compile a Chroma-style ``where`` dict (subset) to a SQL clause.

    Supported: field equality, ``$gte``/``$lte``, ``$in``, and ``$and``.
    Field names are whitelisted to the records schema (no injection).
    """
    if not where:
        return "1=1", []

    def compile_one(cond: dict) -> tuple[str, list]:
        if "$and" in cond:
            parts = [compile_one(c) for c in cond["$and"]]
            return "(" + " AND ".join(p[0] for p in parts) + ")", [v for p in parts for v in p[1]]
        (field, val), = cond.items()
        if field not in _COLUMNS:
            raise ValueError(f"unknown filter field: {field}")
        if isinstance(val, dict):
            ops: list[str] = []
            args: list = []
            for op, operand in val.items():
                if op == "$gte":
                    ops.append(f"{field} >= ?")
                    args.append(operand)
                elif op == "$lte":
                    ops.append(f"{field} <= ?")
                    args.append(operand)
                elif op == "$in":
                    marks = ",".join("?" for _ in operand)
                    ops.append(f"{field} IN ({marks})")
                    args.extend(operand)
                else:
                    raise ValueError(f"unsupported operator: {op}")
            return "(" + " AND ".join(ops) + ")", args
        return f"{field} = ?", [val]

    return compile_one(where)


class VectorStore:
    def __init__(self, store_dir: str, collection: str, embed_cfg: dict, embedding_fn=None) -> None:
        self.dir = Path(store_dir)
        self.dir.mkdir(parents=True, exist_ok=True)
        self.db_path = self.dir / "store.db"
        self.index_path = self.dir / "store.faiss"
        self.collection = collection  # logical name kept for API parity
        self.dim = 384
        self.ef = embedding_fn or FastEmbedFunction(
            embed_cfg["model"],
            embed_cfg.get("hf_mirror", ["https://hf-api.gitee.com", "https://hf-mirror.com"]),
            int(embed_cfg.get("batch_size", 64)),
            int(embed_cfg.get("threads", 1)),
        )
        self._lock = threading.Lock()
        self.con = sqlite3.connect(self.db_path, check_same_thread=False)
        self.con.executescript(_SCHEMA)
        self.index = None
        self._rowids: list[str] = []  # faiss position -> record id
        self._load_or_rebuild()

    # ------------------------------------------------------------------ core
    def _embed(self, texts: list[str]) -> np.ndarray:
        import faiss

        vecs = self.ef(texts)
        arr = np.asarray(vecs, dtype="float32")
        if arr.size:
            arr = arr.reshape(-1, self.dim)
            faiss.normalize_L2(arr)
        return arr

    def _load_or_rebuild(self) -> None:
        import faiss

        count = self.count()
        if self.index_path.exists():
            try:
                idx = faiss.read_index(str(self.index_path))
                if idx.ntotal == count:
                    self.index = idx
                    self._rowids = [r[0] for r in self.con.execute("SELECT id FROM records ORDER BY rowid")]
                    return
                log.warning("[store] faiss/sqlite out of sync (%d vs %d); rebuilding", idx.ntotal, count)
            except Exception as exc:  # noqa: BLE001
                log.warning("[store] could not load faiss index (%s); rebuilding", exc)
        self._rebuild_index()

    def _rebuild_index(self) -> None:
        import faiss

        rows = self.con.execute("SELECT id, vector FROM records ORDER BY rowid").fetchall()
        self._rowids = [r[0] for r in rows]
        if rows:
            log.info("[store] rebuilding index over %d vectors", len(rows))
            arr = np.vstack([np.frombuffer(r[1], dtype="float32") for r in rows])
            faiss.normalize_L2(arr)
        else:
            arr = np.zeros((0, self.dim), dtype="float32")
        idx = faiss.IndexFlatIP(self.dim)
        idx.add(arr)
        self.index = idx
        faiss.write_index(idx, str(self.index_path))

    # ----------------------------------------------------------------- write
    def upsert(self, records: list[Record], batch_size: int = 64) -> int:
        if not records:
            return 0
        with self._lock:
            written = 0
            for i in range(0, len(records), batch_size):
                chunk = records[i : i + batch_size]
                texts = [r.embedding_text() for r in chunk]
                log.info("[store] embedding batch %d-%d / %d", i, i + len(chunk), len(records))
                vectors = self.ef(texts)
                rows = []
                for r, vec in zip(chunk, vectors, strict=True):
                    md = r.search_metadata()
                    blob = np.asarray(vec, dtype="float32").tobytes()
                    rows.append((
                        r.id, md["source"], md["source_site"], md["title"], md["url"],
                        md["published_at"], md["published_ts"], md["lang"],
                        md.get("commodity", ""), md.get("market", ""),
                        md.get("close", 0.0), md.get("unit", ""), r.embedding_text(), blob,
                    ))
                self.con.executemany(
                    """INSERT OR REPLACE INTO records
                       (id, source, source_site, title, url, published_at, published_ts,
                        lang, commodity, market, close, unit, document, vector)
                       VALUES (?,?,?,?,?,?,?,?,?,?,?,?,?,?)""",
                    rows,
                )
                self.con.commit()
                written += len(chunk)
            self._rebuild_index()
        return written

    # ------------------------------------------------------------------ read
    def count(self) -> int:
        return self.con.execute("SELECT COUNT(*) FROM records").fetchone()[0]

    def stats_by_source(self) -> dict[str, int]:
        out = {k: 0 for k in ("news", "policy", "price")}
        for source, n in self.con.execute("SELECT source, COUNT(*) FROM records GROUP BY source"):
            out[source] = n
        return out

    def get_rows(self, where: dict | None = None, limit: int | None = None) -> list[dict]:
        clause, args = _compile_where(where)
        sql = f"SELECT * FROM records WHERE {clause} ORDER BY published_ts DESC"
        if limit:
            sql += f" LIMIT {int(limit)}"
        cur = self.con.execute(sql, args)
        names = [d[0] for d in cur.description]
        return [dict(zip(names, row, strict=True)) for row in cur.fetchall()]

    def query(self, text: str, n_results: int = 5, where: dict | None = None) -> list[dict]:
        if self.index is None or self.index.ntotal == 0:
            return []
        q = self._embed([text])
        probe = min(self.index.ntotal, max(500, n_results * 50))
        sims, positions = self.index.search(q, probe)

        allowed = None
        if where:
            cand_ids = [self._rowids[p] for p in positions[0] if 0 <= p < len(self._rowids)]
            if cand_ids:
                clause, args = _compile_where(where)
                marks = ",".join("?" for _ in cand_ids)
                sql = f"SELECT id FROM records WHERE id IN ({marks}) AND {clause}"
                allowed = {rid for (rid,) in self.con.execute(sql, cand_ids + args)}
            else:
                allowed = set()

        out: list[dict] = []
        names = [d[1] for d in self.con.execute("PRAGMA table_info(records)")]
        names_no_vec = [n for n in names if n != "vector"]
        for sim, pos in zip(sims[0], positions[0], strict=True):
            if pos < 0 or pos >= len(self._rowids):
                continue
            rid = self._rowids[pos]
            if allowed is not None and rid not in allowed:
                continue
            row = self.con.execute(
                "SELECT " + ",".join(names_no_vec) + " FROM records WHERE id = ?", (rid,)
            ).fetchone()
            if row is None:
                continue
            meta = dict(zip(names_no_vec, row, strict=True))
            doc = meta.pop("document")
            out.append(
                {
                    "id": rid,
                    "document": doc,
                    "metadata": meta,
                    "distance": float(1.0 - float(sim)),  # cosine distance
                }
            )
            if len(out) >= n_results:
                break
        return out


def archive_records(records: list[Record], data_dir: str, tag: str) -> Path:
    """Append-only raw JSONL archive — audit trail and offline replay source."""
    import json
    from datetime import datetime, timezone

    raw_dir = Path(data_dir) / "raw"
    raw_dir.mkdir(parents=True, exist_ok=True)
    stamp = datetime.now(timezone.utc).strftime("%Y%m%dT%H%M%SZ")
    path = raw_dir / f"{tag}_{stamp}.jsonl"
    with open(path, "w", encoding="utf-8") as fh:
        for r in records:
            fh.write(json.dumps(r.model_dump(), ensure_ascii=False) + "\n")
    return path
