"""Ingestion orchestrator: collect -> clean -> dedup -> store.

Run:  python -m pipeline.cli ingest [--source all|news|policy|price]
"""

from __future__ import annotations

import logging
from pathlib import Path

from .collectors.mining_rss import MiningRssCollector
from .collectors.policy_mnr import MnrCollector
from .collectors.policy_regcc import RegccCollector
from .collectors.prices_eastmoney import EastmoneyPriceCollector
from .config import load_config, project_root
from .dedup import DedupIndex
from .models import Record
from .net import Net
from .store import VectorStore, archive_records

log = logging.getLogger(__name__)


def build_net(cfg: dict) -> Net:
    http = cfg.get("http", {})
    return Net(
        user_agent=http.get("user_agent", "mining-pipeline/0.1"),
        timeout_sec=float(http.get("timeout_sec", 30)),
        retries=int(http.get("retries", 3)),
        backoff_base_sec=float(http.get("backoff_base_sec", 2.0)),
        crawl_delay_sec=float(http.get("crawl_delay_sec", 1.0)),
    )


def build_collectors(cfg: dict, source_filter: str) -> list:
    net = build_net(cfg)
    run = cfg.get("run", {})
    collectors = []
    src = cfg.get("sources", {})
    if source_filter in ("all", "news"):
        news_cfg = src.get("news", {})
        if news_cfg.get("mining_rss", {}).get("enabled"):
            collectors.append(MiningRssCollector(news_cfg["mining_rss"], net, int(run.get("window_days", 30))))
    if source_filter in ("all", "policy"):
        pol_cfg = src.get("policy", {})
        if pol_cfg.get("regcc", {}).get("enabled"):
            collectors.append(RegccCollector(pol_cfg["regcc"], net))
        if pol_cfg.get("mnr", {}).get("enabled"):
            collectors.append(MnrCollector(pol_cfg["mnr"], net))
    if source_filter in ("all", "price"):
        price_cfg = src.get("price", {})
        if price_cfg.get("eastmoney", {}).get("enabled"):
            collectors.append(
                EastmoneyPriceCollector(price_cfg["eastmoney"], net, int(run.get("price_history_days", 90)))
            )
    return collectors


def _dedup_and_store(all_records: list[Record], cfg: dict, tag: str) -> dict:
    run = cfg.get("run", {})
    max_per_source = int(run.get("max_records_per_source", 400))
    data_dir = str(project_root() / cfg.get("paths", {}).get("data_dir", "data"))

    # --- dedup ---
    index = DedupIndex()
    kept: list[Record] = []
    for rec in all_records:
        rec.ensure_id()
        if rec.source == "price":
            # Price bars are keyed exactly by (series, date); identical closes
            # produce identical titles, so text-based dedup layers would
            # false-positive. Idempotency is guaranteed by the deterministic id.
            kept.append(rec)
            continue
        is_dup, reason = index.is_duplicate(rec.url, (rec.title + "\n" + rec.content)[:4000])
        if is_dup:
            log.debug("[ingest] dropped dup (%s): %s", reason, rec.title[:60])
            continue
        kept.append(rec)

    # --- cap per source kind ---
    by_kind: dict[str, list[Record]] = {}
    for rec in kept:
        by_kind.setdefault(rec.source, []).append(rec)
    capped: list[Record] = []
    for recs in by_kind.values():
        capped.extend(recs[:max_per_source])

    # --- archive raw ---
    archive_path = archive_records(capped, data_dir, tag)
    log.info("[ingest] archived %d records -> %s", len(capped), archive_path)

    # --- embed + store ---
    vcfg = cfg.get("vector", {})
    store = VectorStore(
        str(project_root() / cfg.get("paths", {}).get("store_dir", "data/store")),
        vcfg.get("collection", "mining_tri_source"),
        vcfg,
    )
    written = store.upsert(capped)
    summary = {
        "collected": len(all_records),
        "kept_after_dedup": len(kept),
        "stored": written,
        "dedup_stats": index.stats,
        "by_source": store.stats_by_source(),
        "total_in_store": store.count(),
        "archive": str(archive_path),
    }
    log.info("[ingest] done: %s", summary)
    return summary


def replay(archive_path: str, config_path: str | None = None) -> dict:
    """Offline replay: load records from a raw JSONL archive (written by a
    previous run) and push them through dedup + embed + store. No network."""
    import json

    cfg = load_config(Path(config_path) if config_path else None)
    records: list[Record] = []
    with open(archive_path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                records.append(Record(**json.loads(line)))
    log.info("[replay] loaded %d records from %s", len(records), archive_path)
    return _dedup_and_store(records, cfg, "replay")


def ingest(source_filter: str = "all", config_path: str | None = None) -> dict:
    cfg = load_config(Path(config_path) if config_path else None)
    collectors = build_collectors(cfg, source_filter)
    all_records: list[Record] = []
    for c in collectors:
        try:
            recs = c.collect()
        except Exception:  # noqa: BLE001 - one failing source must not kill the run
            log.exception("[ingest] collector %s crashed; continuing", c.name)
            recs = []
        all_records.extend(recs)
    return _dedup_and_store(all_records, cfg, f"ingest_{source_filter}")
