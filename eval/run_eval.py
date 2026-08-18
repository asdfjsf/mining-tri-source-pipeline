"""Offline evaluation runner.

Runs every ground-truth question through the same code path as the API
(intent -> retrieval -> synthesis) and reports:

* recall@5              — is the gold evidence document in the top-5?
* faithfulness          — fraction of answer tokens grounded in evidence
* reference answer F1   — lexical overlap with the gold answer

Usage:  python -m eval.run_eval [--gt eval/ground_truth.jsonl] [--top-k 5]
"""

from __future__ import annotations

import argparse
import json
from dataclasses import asdict
from pathlib import Path

from pipeline.config import load_config, project_root
from pipeline.store import VectorStore
from serve.answer import synthesize
from serve.intent import parse_intent, window_start_ts
from serve.retrieval import fetch_price_series, search

from .metrics import answer_f1, faithfulness, recall_at_k


def run(gt_path: str, top_k: int = 5) -> dict:
    cfg = load_config()
    vcfg = cfg.get("vector", {})
    store = VectorStore(
        str(project_root() / cfg.get("paths", {}).get("store_dir", "data/store")),
        vcfg.get("collection", "mining_tri_source"),
        vcfg,
    )

    rows = []
    with open(gt_path, encoding="utf-8") as fh:
        for line in fh:
            line = line.strip()
            if line:
                rows.append(json.loads(line))

    recalls, faiths, f1s = [], [], []
    details = []
    for row in rows:
        q = row["question"]
        evidence_ids = row.get("evidence_ids", [])
        intent = parse_intent(q)
        results = search(store, q, intent, top_k=top_k)
        retrieved_ids = [r["id"] for r in results]

        price_rows = None
        if intent.source == "price":
            price_rows = fetch_price_series(store, intent)
            if intent.days:
                ts = window_start_ts(intent.days, intent.explicit_date)
                if ts is not None:
                    price_rows = [r for r in price_rows if r.get("published_ts", 0) >= ts]
        answer = synthesize(intent, results, price_rows)

        rec = recall_at_k(retrieved_ids, evidence_ids, k=top_k)
        evid_texts = [
            f"{r.get('title', '')} {r.get('url', '')} {r.get('snippet', '')}" for r in results
        ]
        faith = faithfulness(answer, evid_texts)
        f1 = answer_f1(answer, row.get("reference_answer", ""))
        recalls.append(rec)
        faiths.append(faith)
        f1s.append(f1)
        details.append(
            {
                "question": q,
                "recall_hit": bool(rec),
                "faithfulness": round(faith, 3),
                "answer_f1": round(f1, 3),
                "top1": results[0]["title"] if results else None,
                "intent": asdict(intent),
            }
        )

    n = len(rows) or 1
    summary = {
        "num_questions": len(rows),
        "recall@5": round(sum(recalls) / n, 4),
        "faithfulness": round(sum(faiths) / n, 4),
        "answer_f1": round(sum(f1s) / n, 4),
        "details": details,
    }
    return summary


def main() -> int:
    parser = argparse.ArgumentParser()
    parser.add_argument("--gt", default=str(Path(__file__).parent / "ground_truth.jsonl"))
    parser.add_argument("--top-k", type=int, default=5)
    parser.add_argument("--out", default=str(Path(__file__).parent / "results.json"))
    args = parser.parse_args()

    summary = run(args.gt, args.top_k)
    with open(args.out, "w", encoding="utf-8") as fh:
        json.dump(summary, fh, ensure_ascii=False, indent=2)

    print(f"questions      : {summary['num_questions']}")
    print(f"recall@{args.top_k}       : {summary['recall@5']:.1%}")
    print(f"faithfulness   : {summary['faithfulness']:.1%}")
    print(f"answer F1      : {summary['answer_f1']:.3f}")
    print(f"details        : {args.out}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
