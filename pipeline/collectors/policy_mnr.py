"""Ministry of Natural Resources (www.mnr.gov.cn) news collector.

Supplementary policy-adjacent source (see DATA_NOTES.md). List markup is
uniform::

    <li><span>2026-08-17</span><a href="./202608/t20260817_2936386.html">标题</a></li>

Pages: index.html, index_2.html, ...  Only items matching a keyword filter
(minerals / rare earths / mining) are kept, since the feed is general MNR news.
"""

from __future__ import annotations

import logging
import re
from urllib.parse import urljoin

from bs4 import BeautifulSoup

from ..clean import clean_article_text, clean_title
from ..models import Record
from ..net import Net
from .base import Collector

log = logging.getLogger(__name__)

_LINK_RE = re.compile(r"\./(\d{6})/t(\d{8})_\d+\.html")


class MnrCollector(Collector):
    name = "policy.mnr"

    def __init__(self, cfg: dict, net: Net) -> None:
        self.list_url = cfg["list_url"]
        self.keywords = cfg.get("keyword_filter", [])
        self.max_pages = int(cfg.get("max_pages", 6))
        self.net = net

    def collect(self) -> list[Record]:
        records: list[Record] = []
        for page in range(1, self.max_pages + 1):
            url = self.list_url + ("index.html" if page == 1 else f"index_{page}.html")
            html = self.net.get_text(url, encoding="utf-8")
            if not html:
                break
            items = self._parse_list(html)
            if not items:
                break
            for link, title, date_iso in items:
                if self.keywords and not any(k in title for k in self.keywords):
                    continue
                rec = self._fetch_article(link, title, date_iso)
                if rec is not None:
                    records.append(rec)
        log.info("[mnr] collected %d records", len(records))
        return records

    def _parse_list(self, html: str) -> list[tuple[str, str, str]]:
        soup = BeautifulSoup(html, "lxml")
        items: list[tuple[str, str, str]] = []
        for li in soup.find_all("li"):
            a = li.find("a", href=_LINK_RE)
            if not a:
                continue
            span = li.find("span")
            date_iso = span.get_text(strip=True) if span else ""
            title = a.get_text(strip=True)
            if not title:
                continue
            items.append((urljoin(self.list_url, a["href"]), title, date_iso))
        return items

    def _fetch_article(self, url: str, title: str, date_iso: str) -> Record | None:
        html = self.net.get_text(url, encoding="utf-8")
        if not html:
            return None
        soup = BeautifulSoup(html, "lxml")
        body_div = soup.find("div", id="content1") or soup.find("div", class_="ky_article_center")
        body = body_div.get_text("\n", strip=True) if body_div else ""
        if not date_iso:
            m = re.search(r"(20\d{2})-(\d{2})-(\d{2})", html)
            date_iso = m.group(0) if m else ""
        return Record(
            source="policy",
            source_site="mnr.gov.cn",
            url=url,
            title=clean_title(title),
            content=clean_article_text(body),
            published_at=f"{date_iso}T00:00:00Z" if date_iso else "",
            lang="zh",
            meta={"category": "自然资源部-要闻"},
        )
