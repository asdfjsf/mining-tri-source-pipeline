from pipeline.models import Record


def test_ensure_id_deterministic_and_unique():
    r1 = Record(source="news", source_site="mining.com", url="https://mining.com/a", title="t")
    r2 = Record(source="news", source_site="mining.com", url="https://mining.com/a", title="t")
    r1.ensure_id()
    r2.ensure_id()
    assert r1.id == r2.id and len(r1.id) == 40


def test_price_id_includes_date_and_series():
    a = Record(source="price", source_site="eastmoney", url="u", title="t",
               meta={"date": "2026-08-17", "series": "109.LCPT"})
    b = Record(source="price", source_site="eastmoney", url="u", title="t",
               meta={"date": "2026-08-18", "series": "109.LCPT"})
    a.ensure_id()
    b.ensure_id()
    assert a.id != b.id


def test_price_embedding_text_contains_numbers():
    r = Record(source="price", source_site="eastmoney", url="u", title="伦敦铜 2026-08-17 收盘价 14130.5 USD/t",
               content="收盘 14130.5", lang="zh",
               meta={"date": "2026-08-17", "market": "LME", "name_cn": "伦敦铜", "close": 14130.5, "unit": "USD/t"})
    text = r.embedding_text()
    assert "14130.5" in text and "LME" in text and "伦敦铜" in text


def test_search_metadata_price_fields():
    r = Record(source="price", source_site="eastmoney", url="u", title="t",
               published_at="2026-08-17T16:00:00Z",
               meta={"commodity": "copper", "market": "LME", "close": 14130.5, "unit": "USD/t"})
    md = r.search_metadata()
    assert md["commodity"] == "copper" and md["close"] == 14130.5 and md["published_ts"] > 0


def test_invalid_source_rejected():
    import pytest
    with pytest.raises(ValueError):
        Record(source="bad", source_site="x", url="u", title="t")  # type: ignore[arg-type]
