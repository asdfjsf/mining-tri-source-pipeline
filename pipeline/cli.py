"""Command-line entrypoint.

Usage:
    python -m pipeline.cli ingest [--source all|news|policy|price] [--config PATH]
    python -m pipeline.cli stats
"""

from __future__ import annotations

import argparse
import json
import logging
import sys

from .config import load_config, project_root
from .ingest import ingest
from .store import VectorStore


def _setup_logging(verbose: bool) -> None:
    logging.basicConfig(
        level=logging.DEBUG if verbose else logging.INFO,
        format="%(asctime)s %(levelname)-7s %(name)s | %(message)s",
        datefmt="%H:%M:%S",
    )
    logging.getLogger("urllib3").setLevel(logging.WARNING)
    logging.getLogger("chromadb").setLevel(logging.WARNING)


def main(argv: list[str] | None = None) -> int:
    parser = argparse.ArgumentParser(prog="mining-pipeline", description="Tri-source mining data pipeline")
    parser.add_argument("-v", "--verbose", action="store_true")
    sub = parser.add_subparsers(dest="cmd", required=True)

    p_ingest = sub.add_parser("ingest", help="collect -> clean -> dedup -> embed -> store")
    p_ingest.add_argument("--source", choices=["all", "news", "policy", "price"], default="all")
    p_ingest.add_argument("--config", default=None)

    p_replay = sub.add_parser("replay", help="offline re-ingest from a raw JSONL archive")
    p_replay.add_argument("--archive", required=True)
    p_replay.add_argument("--config", default=None)

    sub.add_parser("stats", help="show vector store counts")

    args = parser.parse_args(argv)
    _setup_logging(args.verbose)

    if args.cmd == "ingest":
        summary = ingest(args.source, args.config)
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        return 0

    if args.cmd == "replay":
        from .ingest import replay

        summary = replay(args.archive, args.config)
        print(json.dumps(summary, ensure_ascii=False, indent=2))
        return 0

    if args.cmd == "stats":
        cfg = load_config()
        vcfg = cfg.get("vector", {})
        store = VectorStore(
            str(project_root() / cfg.get("paths", {}).get("chroma_dir", "data/chroma")),
            vcfg.get("collection", "mining_tri_source"),
            vcfg,
        )
        print(json.dumps({"total": store.count(), "by_source": store.stats_by_source()}, ensure_ascii=False, indent=2))
        return 0

    return 1


if __name__ == "__main__":
    sys.exit(main())
