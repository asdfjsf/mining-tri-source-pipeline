"""mining.com news collector (WordPress RSS + per-article full text).

Why RSS-first: the feed already carries title/link/pubDate/summary, so we only
pay the full-HTML fetch cost once per article and pagination is a clean
``?paged=N`` loop.  The brief flags this source as "full text needs crawling +
structured extraction" — that is handled by :func:`trafilatura.extract`.
"""

from __future__ import annotations

import logging
from datetime import datetime, timezone
from email.utils import parsedate_to_datetime

import feedparser
import trafilatura

from ..clean import clean_article_text, clean_title
from ..models import Record
from ..net import Net
from .base import Collector

log = logging.getLogger(__name__)


def _parse_pubdate(raw: str) -> str:
    try:
        dt = parsedate_to_datetime(raw)
        if dt.tzinfo is None:
            dt = dt.replace(tzinfo=timezone.utc)
        return dt.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
    except Exception:  # noqa: BLE001 - feed dates are messy; keep the record
        return ""


class MiningRssCollector(Collector):
    name = "news.mining_rss"

    def __init__(self, cfg: dict, net: Net, window_days: int = 30) -> None:
        self.feed_url = cfg["feed_url"]
        self.max_pages = int(cfg.get("max_pages", 4))
        self.fetch_full_text = bool(cfg.get("fetch_full_text", True))
        self.max_full_text = int(cfg.get("max_full_text", 260))
        self.net = net
        self.window_days = window_days

    def collect(self) -> list[Record]:
        records: list[Record] = []
        for page in range(1, self.max_pages + 1):
            url = self.feed_url if page == 1 else f"{self.feed_url}?paged={page}"
            log.info("[mining_rss] fetching feed page %d: %s", page, url)
            text = self.net.get_text(url)
            if not text:
                break
            feed = feedparser.parse(text)
            if not feed.entries:
                break
            for entry in feed.entries:
                rec = self._entry_to_record(entry)
                if rec is not None:
                    records.append(rec)
        # Enrich a bounded number of items with full article text.
        if self.fetch_full_text:
            for rec in records[: self.max_full_text]:
                self._attach_full_text(rec)
        log.info("[mining_rss] collected %d records", len(records))
        return records

    def _entry_to_record(self, entry) -> Record | None:
        link = entry.get("link") or ""
        title = clean_title(entry.get("title", ""))
        if not link or not title:
            return None
        summary = entry.get("summary", "")
        return Record(
            source="news",
            source_site="mining.com",
            url=link,
            title=title,
            content=clean_article_text(summary, max_chars=2000),
            published_at=_parse_pubdate(entry.get("published", "")),
            lang="en",
            meta={"feed_tags": [t.get("term", "") for t in entry.get("tags", [])]},
        )

    def _attach_full_text(self, rec: Record) -> None:
        html = self.net.get_text(rec.url)
        if not html:
            return
        extracted = trafilatura.extract(
            html, include_comments=False, include_tables=True, no_fallback=False
        )
        if extracted:
            rec.content = clean_article_text(extracted, max_chars=6000)
