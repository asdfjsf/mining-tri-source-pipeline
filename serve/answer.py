"""Extractive, fully-grounded answer synthesis (no LLM).

Every sentence in the answer is copied/aggregated from retrieved evidence, so
answer faithfulness is guaranteed by construction and each claim carries a
citation. Two templates:

* price intent  -> aggregate the numeric series (latest close + window change)
* text intent   -> top-N evidence bullets with source links
"""

from __future__ import annotations

import re

from .intent import Intent

_SENT_SPLIT = re.compile(r"(?<=[。！？!?])\s*")


def _first_sentences(text: str, n: int = 2, max_chars: int = 160) -> str:
    text = (text or "").replace("\n", " ").strip()
    parts = _SENT_SPLIT.split(text)
    out = "".join(parts[:n]).strip()
    if len(out) > max_chars:
        out = out[:max_chars].rstrip() + "…"
    return out


def synthesize_price_answer(intent: Intent, rows: list[dict]) -> str:
    if not rows:
        return "未检索到符合条件的价格数据。"
    window = intent.days or 7
    # rows are newest-first; group by market for readability
    by_market: dict[str, list[dict]] = {}
    for r in rows:
        by_market.setdefault(r.get("market", ""), []).append(r)

    lines = [f"近 {window} 天相关金属价格（数据来源：东方财富延时行情，入库时间见各条目）："]
    for market, mrows in by_market.items():
        if not mrows:
            continue
        latest = mrows[0]
        series = mrows[: window + 1]
        oldest = series[-1]
        close_now = float(latest.get("close", 0) or 0)
        close_then = float(oldest.get("close", 0) or 0)
        chg = ""
        if close_then:
            pct = (close_now - close_then) / close_then * 100.0
            chg = f"，区间涨跌 {pct:+.2f}%"
        lines.append(
            f"- {market} {latest.get('name_cn', '')}：最新收盘（{latest.get('title', '')}）"
            f"{close_now:g} {latest.get('unit', '')}{chg}"
        )
        for r in series[:5]:
            lines.append(f"  · {r.get('title', '')}")
    lines.append("注：LME 为综合（3个月）延时价格；国内为对应主力合约结算口径。")
    return "\n".join(lines)


def synthesize_text_answer(intent: Intent, results: list[dict]) -> str:
    if not results:
        return "未检索到相关内容，请尝试更换关键词或放宽时间范围。"
    q = intent.raw_question or "该问题"
    lines = [f"针对“{q}”，检索到以下最相关信息（共 {len(results)} 条，按相关度排序）："]
    for i, r in enumerate(results, 1):
        title = r.get("title", "(无标题)")
        date = (r.get("published_at", "") or "")[:10]
        site = r.get("source_site", "")
        snippet = _first_sentences(r.get("snippet", ""))
        line = f"[{i}] {title}（{date}，{site}）"
        if snippet and snippet != title:
            line += f"\n    摘要：{snippet}"
        if r.get("url"):
            line += f"\n    链接：{r['url']}"
        lines.append(line)
    return "\n".join(lines)


def synthesize(intent: Intent, results: list[dict], price_rows: list[dict] | None = None) -> str:
    if intent.source in ("news", "policy"):
        return synthesize_text_answer(intent, results)
    if intent.source == "price" or (price_rows and intent.commodity):
        return synthesize_price_answer(intent, price_rows or [])
    return synthesize_text_answer(intent, results)
