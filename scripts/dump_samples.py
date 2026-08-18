"""Dev utility: dump sample records per source from the vector store.

Used to hand-build eval/ground_truth.jsonl against REAL ingested records:

    python scripts/dump_samples.py [--n 15]
"""

from __future__ import annotations

import argparse
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from pipeline.config import load_config, project_root  # noqa: E402
from pipeline.store import VectorStore  # noqa: E402


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--n", type=int, default=15, help="samples per source")
    args = parser.parse_args()

    cfg = load_config()
    vcfg = cfg.get("vector", {})
    store = VectorStore(
        str(project_root() / cfg.get("paths", {}).get("chroma_dir", "data/chroma")),
        vcfg.get("collection", "mining_tri_source"),
        vcfg,
    )
    for kind in ("news", "policy", "price"):
        res = store.col.get(where={"source": kind}, include=["metadatas"], limit=10000)
        print(f"\n===== {kind}: {len(res['ids'])} records =====")
        rows = sorted(
            zip(res["ids"], res["metadatas"]),
            key=lambda x: x[1].get("published_ts", 0),
            reverse=True,
        )
        for _id, meta in rows[: args.n]:
            print(f"{_id[:12]}  {(meta.get('published_at') or '')[:10]}  {meta.get('title', '')[:80]}")
        if kind == "price":
            series: dict[str, int] = {}
            for _, meta in rows:
                key = f"{meta.get('market')}/{meta.get('commodity')}"
                series[key] = series.get(key, 0) + 1
            print("series counts:", series)
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
