"""Metal price collector: Eastmoney kline JSON API.

One unified adapter yields daily bars for all required series:

* LME copper / zinc / nickel  (secid 109.LCPT / LZNT / LNKT, USD/t, delayed)
* SHFE copper                 (secid 113.cu2609, CNY/t)
* GFEX lithium carbonate      (secid 225.lc2609, CNY/t) — lithium futures
  trade on GFEX, not SHFE; see DATA_NOTES.md for the correction
* DCE iron ore                (secid 114.i2609, CNY/t) — substitute for the
  paywalled Mysteel (上海钢联) index; see DATA_NOTES.md

Each bar becomes one ``Record`` with source="price"; the embedding text is a
natural-language sentence so queries like "最近铜价怎么样" can hit it.
"""

from __future__ import annotations

import json
import logging
import re
from datetime import datetime, timezone

from ..models import Record
from ..net import Net
from .base import Collector

log = logging.getLogger(__name__)

_FIELDS1 = "f1,f2,f3,f4,f5,f6"
_FIELDS2 = "f51,f52,f53,f54,f55,f56,f57"  # date,open,close,high,low,volume,amount


class EastmoneyPriceCollector(Collector):
    name = "price.eastmoney"

    def __init__(self, cfg: dict, net: Net, history_days: int = 90) -> None:
        self.net = net
        self.kline_url = cfg["kline_url"]
        self.ut = cfg.get("ut", "")
        self.series: dict[str, dict] = cfg.get("series", {})
        self.history_days = history_days

    def collect(self) -> list[Record]:
        records: list[Record] = []
        for secid, meta in self.series.items():
            bars = self._fetch_kline(secid)
            if not bars and meta.get("sina_symbol"):
                log.info("[eastmoney] %s empty; falling back to sina (%s)", secid, meta["sina_symbol"])
                bars = self._fetch_kline_sina(meta["sina_symbol"])
            for bar in bars:
                rec = self._bar_to_record(secid, meta, bar)
                if rec is not None:
                    records.append(rec)
            log.info("[price] %s -> %d bars", secid, len(bars))
        return records

    def _fetch_kline_sina(self, symbol: str) -> list[str]:
        """Fallback: Sina futures daily kline (domestic contracts).

        Returns bars normalised to the eastmoney CSV shape:
        date,open,close,high,low,volume,amount
        """
        url = (
            "https://stock2.finance.sina.com.cn/futures/api/jsonp.php/"
            f"var%20t=/InnerFuturesNewService.getDailyKLine?symbol={symbol}"
        )
        resp = self.net.get(url, headers={"Referer": "https://finance.sina.com.cn"})
        if resp is None:
            return []
        m = re.search(r"\((\[.*\])\)", resp.text, re.S)
        if not m:
            log.warning("[sina] unparsable kline payload for %s", symbol)
            return []
        try:
            rows = json.loads(m.group(1))
        except ValueError:
            log.warning("[sina] bad JSON for %s", symbol)
            return []
        return [f"{r['d']},{r['o']},{r['c']},{r['h']},{r['l']},{r.get('v', 0)},0" for r in rows]

    def _fetch_kline(self, secid: str) -> list[str]:
        params = {
            "secid": secid,
            "ut": self.ut,
            "klt": "101",  # daily
            "fqt": "0",
            "lmt": str(min(self.history_days + 40, 320)),
            "end": "20500101",
            "fields1": _FIELDS1,
            "fields2": _FIELDS2,
        }
        resp = self.net.get(self.kline_url, params=params)
        if resp is None:
            log.warning("[eastmoney] giving up on %s after retries", secid)
            return []
        try:
            data = resp.json().get("data") or {}
            return list(data.get("klines", []))
        except ValueError:
            log.warning("[eastmoney] bad JSON for %s", secid)
            return []

    def _bar_to_record(self, secid: str, meta: dict, bar: str) -> Record | None:
        parts = bar.split(",")
        if len(parts) < 7:
            return None
        date, open_p, close_p, high, low, volume, amount = parts[:7]
        try:
            close_v = float(close_p)
            open_v = float(open_p)
            high_v = float(high)
            low_v = float(low)
        except ValueError:
            return None
        commodity = meta["commodity"]
        market = meta["market"]
        name_cn = meta.get("name_cn", commodity)
        unit = meta.get("unit", "")
        # trading date is UTC+8; store as UTC ISO timestamp
        dt = datetime.fromisoformat(f"{date}T00:00:00+08:00")
        published_utc = dt.astimezone(timezone.utc).strftime("%Y-%m-%dT%H:%M:%SZ")
        content = (
            f"{date}，{market}市场{name_cn}（{commodity}）收盘价 {close_v:g} {unit}，"
            f"开盘 {open_v:g}，最高 {high_v:g}，最低 {low_v:g}。"
        )
        title = f"{name_cn} {date} 收盘价 {close_v:g} {unit}"
        return Record(
            source="price",
            source_site="eastmoney",
            url=f"https://quote.eastmoney.com/globalfuture/{secid.replace('.', '_')}.html",
            title=title,
            content=content,
            published_at=published_utc,
            lang="zh",
            meta={
                "commodity": commodity,
                "market": market,
                "name_cn": name_cn,
                "unit": unit,
                "series": secid,
                "date": date,
                "open": open_v,
                "close": close_v,
                "high": high_v,
                "low": low_v,
                "volume": volume,
                "amount": amount,
            },
        )
