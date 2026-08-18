"""China Rare Earth Group (www.regcc.cn) policy/news collector.

The official site of 中国稀土集团 is a static CMS:

* list pages:  /zgxtjt/<category>/list.shtml, list_2.shtml, ...
* item markup: <a href="/zgxtjt/<cat>/<yyyymm>/<hash>.shtml" title="...">
               with <span class="year"> / <span class="day"> nearby
* article page: <h1 class="article-title"> + <div class="article-content ...">

DISR (Australia) was the alternate source named in the brief; it is not
reachable from this network (connection reset), so per the brief's
"either/or" this collector covers the Chinese official site instead.
See DATA_NOTES.md for the deviation record.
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

_DATE_RE = re.compile(r"(20\d{2})[-/年](\d{1,2})[-/月](\d{1,2})")


class RegccCollector(Collector):
    name = "policy.regcc"

    def __init__(self, cfg: dict, net: Net) -> None:
        self.base_url = cfg["base_url"]
        self.categories: dict[str, str] = cfg.get("categories", {})
        self.max_pages = int(cfg.get("max_pages_per_category", 3))
        self.net = net

    def collect(self) -> list[Record]:
        records: list[Record] = []
        for cat, label in self.categories.items():
            records.extend(self._collect_category(cat, label))
        log.info("[regcc] collected %d records", len(records))
        return records

    def _list_url(self, cat: str, page: int) -> str:
        name = "list.shtml" if page == 1 else f"list_{page}.shtml"
        return urljoin(self.base_url, f"{cat}/{name}")

    def _collect_category(self, cat: str, label: str) -> list[Record]:
        out: list[Record] = []
        for page in range(1, self.max_pages + 1):
            url = self._list_url(cat, page)
            html = self.net.get_text(url, encoding="utf-8")
            if not html:
                break
            items = self._parse_list(html, cat)
            if not items:
                break
            for link, title, date_iso in items:
                rec = self._fetch_article(link, title, date_iso, label)
                if rec is not None:
                    out.append(rec)
        return out

    def _parse_list(self, html: str, cat: str) -> list[tuple[str, str, str]]:
        soup = BeautifulSoup(html, "lxml")
        seen: set[str] = set()
        items: list[tuple[str, str, str]] = []
        pattern = re.compile(rf"/zgxtjt/{cat}/(\d{{6}})/[0-9a-f]+\.shtml")
        for a in soup.find_all("a", href=pattern):
            href = a.get("href", "")
            if href in seen:
                continue
            seen.add(href)
            title = (a.get("title") or a.get_text(strip=True) or "").strip()
            if not title:
                continue
            # date: sibling .times block with year/day spans if present
            date_iso = ""
            times = a.find("div", class_="times")
            if times:
                year = times.find("span", class_="year")
                day = times.find("span", class_="day")
                if year and day:
                    ym = year.get_text(strip=True)
                    d = day.get_text(strip=True).zfill(2)
                    if re.fullmatch(r"20\d{2}-\d{2}", ym):
                        date_iso = f"{ym}-{d}"
            m = pattern.search(href)
            if not date_iso and m:
                ym = m.group(1)
                date_iso = f"{ym[:4]}-{ym[4:6]}-01"
            items.append((urljoin(self.base_url, href), title, date_iso))
        return items

    def _fetch_article(self, url: str, title: str, date_iso: str, label: str) -> Record | None:
        html = self.net.get_text(url, encoding="utf-8")
        if not html:
            return None
        soup = BeautifulSoup(html, "lxml")
        h1 = soup.find("h1", class_="article-title")
        full_title = clean_title(h1.get_text(strip=True)) if h1 else clean_title(title)
        body_div = soup.find("div", class_="article-content") or soup.find(
            "div", class_="article-content-body"
        )
        body = body_div.get_text("\n", strip=True) if body_div else ""
        if not date_iso:
            m = _DATE_RE.search(html)
            if m:
                date_iso = f"{m.group(1)}-{int(m.group(2)):02d}-{int(m.group(3)):02d}"
        return Record(
            source="policy",
            source_site="regcc.cn",
            url=url,
            title=full_title,
            content=clean_article_text(body),
            published_at=f"{date_iso}T00:00:00Z" if date_iso else "",
            lang="zh",
            meta={"category": label},
        )
