"""VectorStore tests with a deterministic stub embedding (no model download)."""

import hashlib

from pipeline.models import Record
from pipeline.store import VectorStore, _compile_where


class StubEmbed:
    """Char-bag hashing embedding: each character votes into a hashed dim.
    Overlapping texts become near-parallel, so ranking assertions are meaningful
    without downloading a real model."""

    def __init__(self, dim: int = 384) -> None:
        self.dim = dim

    def __call__(self, texts):
        out = []
        for t in texts:
            vec = [0.0] * self.dim
            for ch in t:
                if ch.isspace():
                    continue
                vec[int.from_bytes(hashlib.sha256(ch.encode("utf-8")).digest()[:4], "big") % self.dim] += 1.0
            norm = sum(v * v for v in vec) ** 0.5 or 1.0
            out.append([v / norm for v in vec])
        return out


def _make_store(tmp_path) -> VectorStore:
    return VectorStore(
        str(tmp_path / "store"), "test", {"model": "stub"}, embedding_fn=StubEmbed()
    )


def _rec(rid, source, title, ts, commodity="", market="", close=0.0) -> Record:
    r = Record(
        source=source,
        source_site="site.test",
        url=f"https://site.test/{rid}",
        title=title,
        content=title,
        published_at="2026-08-17T00:00:00Z",
        meta={"commodity": commodity, "market": market, "close": close, "unit": "USD/t",
              "date": "2026-08-17", "series": rid} if source == "price" else {},
    )
    r.id = rid
    r.published_at = f"2026-08-{max(1, min(28, ts)):02d}T00:00:00Z"
    return r


def test_upsert_and_count(tmp_path):
    store = _make_store(tmp_path)
    recs = [_rec(f"r{i}", "news", f"新闻标题 {i}", i + 1) for i in range(5)]
    assert store.upsert(recs) == 5
    assert store.count() == 5


def test_upsert_idempotent(tmp_path):
    store = _make_store(tmp_path)
    recs = [_rec("a", "news", "同一条新闻", 1)]
    store.upsert(recs)
    store.upsert(recs)  # re-ingest must not duplicate
    assert store.count() == 1


def test_query_returns_metadata_and_sorted(tmp_path):
    store = _make_store(tmp_path)
    store.upsert([_rec(f"r{i}", "news", f"文章 {i}", i + 1) for i in range(10)])
    hits = store.query("文章 3", n_results=4)
    assert len(hits) == 4
    assert all({"id", "document", "metadata", "distance"} <= set(h) for h in hits)
    # exact self-match must rank first (cosine similarity 1.0 -> distance 0.0)
    assert hits[0]["metadata"]["title"] == "文章 3"
    assert hits[0]["distance"] < 1e-6


def test_query_where_filter(tmp_path):
    store = _make_store(tmp_path)
    store.upsert(
        [_rec("n1", "news", "新闻一", 1), _rec("p1", "policy", "政策一", 2),
         _rec("pr1", "price", "价格一", 3, commodity="copper", market="LME", close=1.0)]
    )
    hits = store.query("任意查询", n_results=10, where={"source": "policy"})
    assert len(hits) == 1 and hits[0]["metadata"]["source"] == "policy"

    hits = store.query(
        "任意查询", n_results=10,
        where={"$and": [{"source": "price"}, {"commodity": "copper"}, {"market": "LME"}]},
    )
    assert len(hits) == 1 and hits[0]["metadata"]["commodity"] == "copper"


def test_get_rows_ts_filter(tmp_path):
    store = _make_store(tmp_path)
    store.upsert([_rec(f"r{i}", "price", f"bar {i}", i + 1, commodity="copper", close=float(i)) for i in range(10)])
    # records span 2026-08-01 .. 2026-08-10; threshold = 2026-08-06 UTC
    rows = store.get_rows(where={"published_ts": {"$gte": 1785974400.0}})
    assert len(rows) == 5
    assert all(r["published_ts"] >= 1785974400.0 for r in rows)


def test_stats_by_source(tmp_path):
    store = _make_store(tmp_path)
    store.upsert([_rec("n1", "news", "x", 1), _rec("p1", "policy", "y", 2)])
    stats = store.stats_by_source()
    assert stats["news"] == 1 and stats["policy"] == 1 and stats["price"] == 0


def test_compile_where_rejects_unknown_field():
    import pytest

    with pytest.raises(ValueError):
        _compile_where({"nonexistent_field": 1})


def test_reopen_persistence(tmp_path):
    store = _make_store(tmp_path)
    store.upsert([_rec("a", "news", "持久化测试", 5)])
    del store
    store2 = _make_store(tmp_path)
    assert store2.count() == 1
    hits = store2.query("持久化测试", n_results=1)
    assert hits[0]["metadata"]["title"] == "持久化测试"
