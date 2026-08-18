"""Natural-language query intent parsing (rule-based, zh + en).

No LLM is involved: deterministic regex/keyword rules extract
``source`` / ``commodity`` / ``market`` / ``time window`` / ``boost keywords``
from the question, which drive vector-store filtering and answer synthesis.
"""

from __future__ import annotations

import re
from dataclasses import dataclass, field
from datetime import datetime, timedelta, timezone

COMMODITY_PATTERNS: list[tuple[str, re.Pattern]] = [
    ("iron ore", re.compile(r"铁矿|铁矿石|iron\s*ore", re.I)),
    ("lithium", re.compile(r"碳酸锂|锂|lithium", re.I)),
    ("copper", re.compile(r"铜|copper", re.I)),
    ("zinc", re.compile(r"锌|zinc", re.I)),
    ("nickel", re.compile(r"镍|nickel", re.I)),
    ("rare earth", re.compile(r"稀土|rare\s*earth", re.I)),
]

MARKET_PATTERNS: list[tuple[str, re.Pattern]] = [
    ("LME", re.compile(r"LME|伦铜|伦锌|伦镍|伦敦金属|伦敦", re.I)),
    ("SHFE", re.compile(r"SHFE|上期所|沪铜|沪锌|沪镍|上海期货", re.I)),
    ("GFEX", re.compile(r"GFEX|广期所|广州期货", re.I)),
    ("DCE", re.compile(r"DCE|大商所|大连商品|连铁", re.I)),
]

SOURCE_PATTERNS: list[tuple[str, re.Pattern]] = [
    ("news", re.compile(r"新闻|资讯|消息|报道|news", re.I)),
    ("policy", re.compile(r"政策|法规|规定|公告|监管|policy", re.I)),
    ("price", re.compile(r"价格|行情|报价|走势|涨跌|收盘价|price", re.I)),
]

BOOST_KEYWORDS = [
    "澳洲", "澳大利亚", "Australia", "智利", "Chile", "印尼", "刚果",
    "出口", "进口", "禁令", "关税", "配额", "制裁", "储量", "产量",
    "投产", "罢工", "减产", "扩产", "收购", "勘探",
]

_CN_NUM = {"一": 1, "二": 2, "两": 2, "三": 3, "四": 4, "五": 5, "六": 6, "七": 7, "八": 8, "九": 9, "十": 10}


@dataclass
class Intent:
    source: str | None = None
    commodity: str | None = None
    market: str | None = None
    days: int | None = None
    explicit_date: str | None = None  # YYYY-MM-DD
    keywords: list[str] = field(default_factory=list)
    raw_question: str = ""


def _parse_time(q: str) -> tuple[int | None, str | None]:
    m = re.search(r"(\d{4})\s*年\s*(\d{1,2})\s*月\s*(\d{1,2})\s*日", q)
    if m:
        return None, f"{int(m.group(1)):04d}-{int(m.group(2)):02d}-{int(m.group(3)):02d}"
    m = re.search(r"(\d{4})[-/](\d{1,2})[-/](\d{1,2})", q)
    if m:
        return None, f"{int(m.group(1)):04d}-{int(m.group(2)):02d}-{int(m.group(3)):02d}"

    m = re.search(r"(?:近|最近|过去)\s*(\d+)\s*天|last\s+(\d+)\s+days?|past\s+(\d+)\s+days?", q, re.I)
    if m:
        n = int(next(g for g in m.groups() if g))
        return min(max(n, 1), 365), None
    m = re.search(r"(?:近|最近|过去)\s*(\d+)\s*(?:周|个星期)|last\s+(\d+)\s+weeks?", q, re.I)
    if m:
        n = int(next(g for g in m.groups() if g))
        return min(n * 7, 365), None
    m = re.search(r"(?:近|最近|过去)\s*([一二两三四五六七八九十])\s*(?:周|个星期)", q)
    if m:
        n = _CN_NUM.get(m.group(1), 1)
        return min(n * 7, 365), None
    if re.search(r"近一个月|最近一个月|last month|过去一个月", q, re.I):
        return 30, None
    if re.search(r"本周|这周|this week", q, re.I):
        return 7, None
    if re.search(r"今日|今天|today", q, re.I):
        return 1, None
    if re.search(r"昨日|昨天|yesterday", q, re.I):
        return 2, None
    return None, None


def parse_intent(question: str) -> Intent:
    q = question or ""
    intent = Intent(raw_question=q)

    for name, pat in SOURCE_PATTERNS:
        if pat.search(q):
            intent.source = name
            break
    for name, pat in COMMODITY_PATTERNS:
        if pat.search(q):
            intent.commodity = name
            break
    for name, pat in MARKET_PATTERNS:
        if pat.search(q):
            intent.market = name
            break

    intent.days, intent.explicit_date = _parse_time(q)
    ql = q.lower()
    intent.keywords = [k for k in BOOST_KEYWORDS if k.lower() in ql]
    return intent


def window_start_ts(days: int | None, explicit_date: str | None, now: datetime | None = None) -> float | None:
    """Return a UTC timestamp lower bound for retrieval filters, if any."""
    now = now or datetime.now(timezone.utc)
    if explicit_date:
        try:
            d = datetime.strptime(explicit_date, "%Y-%m-%d").replace(tzinfo=timezone.utc)
            # CN exchange bars store trading-date midnight as UTC+8 (= prev day 16:00Z);
            # shift the bound back so same-trading-day bars are included.
            return (d - timedelta(hours=8)).timestamp()
        except ValueError:
            return None
    if days:
        return (now - timedelta(days=days)).timestamp()
    return None
