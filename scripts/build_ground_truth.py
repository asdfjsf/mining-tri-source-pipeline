"""One-shot builder for eval/ground_truth.jsonl.

Resolves each question's evidence record id from the live store by title/date
matching, so the evaluation is anchored to REAL ingested records (not made-up
ids). Run:  python scripts/build_ground_truth.py
"""

from __future__ import annotations

import json
import sys
from pathlib import Path

sys.path.insert(0, str(Path(__file__).resolve().parent.parent))

from pipeline.config import load_config, project_root  # noqa: E402
from pipeline.store import VectorStore  # noqa: E402

# (source, title_substring or price spec, question, reference_answer)
ENTRIES = [
    # ---------------- news ----------------
    ("news", {"title_like": "Korea taps Glencore"},
     "韩国和嘉能可最近达成了什么铜供应协议？",
     "韩国与嘉能可（Glencore）达成约10亿美元贷款的铜供应协议。"),
    ("news", {"title_like": "OceanaGold expands to Australia"},
     "OceanaGold收购Ausgold的交易金额大概是多少？",
     "OceanaGold以约5.53亿澳元收购澳大利亚的Ausgold，扩展其澳洲业务。"),
    ("news", {"title_like": "Copper price holds near record"},
     "最近有什么关于铜价接近历史高位的新闻报道？",
     "有报道称铜价维持在接近纪录高位的水平，伦敦金属交易所仓库出现竞标大战。"),
    ("news", {"title_like": "American rare Earths"},
     "美国稀土磁体生产方面有什么新动作？",
     "American Rare Earths与Novex合作，计划扩大美国本土磁体生产。"),
    ("news", {"title_like": "Equinox Gold gains key federal permit"},
     "Equinox Gold的South Railroad项目有什么进展？",
     "Equinox Gold获得South Railroad项目的关键联邦许可，并启动早期工程。"),
    ("news", {"title_like": "Simandou"},
     "最近有关于Simandou项目的评论吗？",
     "有评论文章讨论西芒杜（Simandou）铁矿项目引发的争议与关注。"),
    ("news", {"title_like": "AngloGold Ashanti"},
     "AngloGold Ashanti最近有什么收购动作？",
     "AngloGold Ashanti达成约4200万美元交易，将其在Thesis项目的权益翻倍。"),
    # ---------------- policy ----------------
    ("policy", {"title_like": "盗采稀土"},
     "湖南最近侦破的非法盗采稀土案情况如何？",
     "湖南侦破特大非法盗采稀土案，盗采稀土矿50余吨，涉案总价值约160万元。"),
    ("policy", {"title_like": "稀土开采、冶炼分离总量控制指标"},
     "2022年稀土开采和冶炼分离总量控制指标是哪个部门发布的？",
     "由工业和信息化部、自然资源部发布2022年第二批稀土开采、冶炼分离总量控制指标通知。"),
    ("policy", {"title_like": "矿业绿色转型"},
     "我国矿业绿色转型发展的最新表述是什么？",
     "相关报道指出我国正深入推进矿业绿色转型发展。"),
    ("policy", {"title_like": "深地探测与矿产勘查"},
     "深地探测与矿产领域最近有什么实验室活动？",
     "深地探测与矿产勘查全国重点实验室召开科技贡献奖颁奖大会。"),
    ("policy", {"title_like": "永磁材料"},
     "中国电科在稀土永磁材料上有什么进展？",
     "中国电科9所研制出高矫顽力低重稀土钕铁硼永磁材料。"),
    ("policy", {"title_like": "地质灾害橙色预警"},
     "自然资源部和中国气象局联合发布了什么颜色的地质灾害预警？",
     "自然资源部与中国气象局联合发布地质灾害橙色预警。"),
    # ---------------- price ----------------
    ("price", {"market": "LME", "commodity": "copper", "latest": True},
     "最新一个交易日LME铜的收盘价是多少？", None),
    ("price", {"market": "SHFE", "commodity": "copper", "latest": True},
     "沪铜主力合约最新收盘价大概多少？", None),
    ("price", {"market": "GFEX", "commodity": "lithium", "latest": True},
     "碳酸锂期货最近的价格是多少？", None),
    ("price", {"market": "DCE", "commodity": "iron ore", "latest": True},
     "铁矿石期货最新收盘价是多少？", None),
    ("price", {"market": "LME", "commodity": "zinc", "latest": True},
     "伦敦锌最新价格如何？", None),
    ("price", {"market": "SHFE", "commodity": "nickel", "latest": True},
     "沪镍最近的价格水平？", None),
    ("price", {"market": "LME", "commodity": "nickel", "latest": True},
     "伦敦镍最新收盘价是多少？", None),
]


def resolve(store: VectorStore, source: str, spec: dict) -> tuple[str, dict]:
    if source == "price":
        where = {"$and": [{"source": "price"}, {"market": spec["market"]}, {"commodity": spec["commodity"]}]}
        rows = store.get_rows(where=where, limit=1)  # get_rows orders by published_ts desc
        if not rows:
            raise RuntimeError(f"no price row for {spec}")
        return rows[0]["id"], rows[0]
    where = {"source": source}
    for row in store.get_rows(where=where):
        if spec["title_like"] in (row.get("title") or ""):
            return row["id"], row
    raise RuntimeError(f"no record matching {spec}")


def main() -> int:
    cfg = load_config()
    vcfg = cfg.get("vector", {})
    store = VectorStore(
        str(project_root() / cfg.get("paths", {}).get("store_dir", "data/store")),
        vcfg.get("collection", "mining_tri_source"),
        vcfg,
    )
    out_path = Path(__file__).resolve().parent.parent / "eval" / "ground_truth.jsonl"
    n = 0
    with open(out_path, "w", encoding="utf-8") as fh:
        for i, (source, spec, question, ref) in enumerate(ENTRIES, 1):
            eid, row = resolve(store, source, spec)
            if source == "price":
                close = row.get("close")
                unit = row.get("unit", "")
                date = (row.get("title") or "").split()[1] if len((row.get("title") or "").split()) > 1 else ""
                ref = f"{date} {row.get('market', '')}市场{row.get('commodity', '')}收盘价{close:g}{unit}。"
            fh.write(json.dumps(
                {"id": f"gt{i:02d}", "source": source, "question": question,
                 "evidence_ids": [eid], "reference_answer": ref},
                ensure_ascii=False) + "\n")
            n += 1
    print(f"wrote {n} entries -> {out_path}")
    return 0


if __name__ == "__main__":
    raise SystemExit(main())
