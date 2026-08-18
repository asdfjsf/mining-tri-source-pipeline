# Mining Tri-Source Pipeline (news · policy · price → RAG `/query`)

24h 交付：矿业 **新闻 + 关键矿产政策 + 金属价格** 三源聚合管线。采集 → 清洗 → 去重 → 向量化入库（FAISS + SQLite），对外提供 `POST /query` 自然语言问答接口（如 *"近 7 天澳洲锂出口政策有何变化？"*），并附 20 条 ground-truth 的自动评测（recall@5 + answer faithfulness）。

**零外部 API key**：嵌入用本地 ONNX 多语言模型（FastEmbed），问答用「意图解析 → 过滤向量检索 → 抽取式带引用回答」，可离线复现。

```
┌─────────────┐   ┌──────────────┐   ┌──────────────┐   ┌──────────────┐   ┌────────────┐
│  collect/   │ → │  clean.py    │ → │  dedup.py    │ → │  embed.py    │ → │ store.py   │
│ mining.com  │   │ NFKC/boiler- │   │ canonical URL│   │ FastEmbed    │   │ FAISS +    │
│ regcc.cn    │   │ plate strip  │   │ + SHA1 exact │   │ MiniLM-zh/en │   │ SQLite     │
│ mnr.gov.cn  │   │ trafilatura  │   │ + MinHash-LSH│   │ (ONNX, local)│   │ upsert by  │
│ eastmoney   │   └──────────────┘   └──────────────┘   └──────────────┘   │ det. id    │
└─────────────┘                                                              └─────┬──────┘
                                                              serve/ (FastAPI) ←───┘
                                              intent → filtered vector search → extractive answer
                                                              eval/  (20 Q&A, recall@5 + faithfulness)
```

## Quickstart (≈5 min)

```bash
# 1) install (Python ≥3.10)
pip install -e ".[dev]"

# 2) collect -> clean -> dedup -> embed -> vector store
python -m pipeline.cli ingest --source all

# 3) serve
python -m uvicorn serve.app:app --host 0.0.0.0 --port 8000

# 4) ask
curl -s http://127.0.0.1:8000/query \
  -H "Content-Type: application/json" \
  -d '{"question": "近7天澳洲锂出口政策有何变化？", "top_k": 5}'

# 5) offline evaluation (20 ground-truth questions)
python -m eval.run_eval

# unit tests + lint
pytest
ruff check .
```

首次 ingest 会从 HuggingFace（或自动回退 hf-mirror.com）下载约 470MB 的多语言嵌入模型，之后全程离线。

## Repository layout (task deliverables mapping)

| Deliverable | Path |
|---|---|
| `pipeline/` 采集+清洗+去重+入库 | `pipeline/collectors/` · `clean.py` · `dedup.py` · `store.py` · `ingest.py` · `cli.py` |
| `serve/` FastAPI `/query` | `serve/app.py`（+ `intent.py` 意图解析、`retrieval.py` 过滤检索、`answer.py` 抽取式回答） |
| `eval/` 20 条 ground truth + 自动评测 | `eval/ground_truth.jsonl` · `eval/run_eval.py` · `eval/metrics.py` |
| `DATA_NOTES.md` schema/字段/主键/去重 | `DATA_NOTES.md` |

## API

### `POST /query`
```json
{ "question": "最近一周LME铜价走势", "top_k": 5 }
```
Response: `intent`（解析出的 source/commodity/market/时间窗/关键词）、`answer`（带引用的抽取式回答）、`results`（top-k 证据：标题/日期/来源/链接/相关度）、`elapsed_ms`。

意图解析规则（`serve/intent.py`，纯正则、中英双语、可单测）：

* 时间：近N天 / 最近N周 / 本周 / 今日 / `2026年8月15日` / `last 3 days` …
* 来源：新闻·资讯 → news；政策·公告·监管 → policy；价格·行情·走势 → price
* 品种：铜/锌/镍/碳酸锂/铁矿石/稀土（中英映射）；市场：LME/SHFE/GFEX/DCE
* 关键词加权：澳洲/出口/禁令/罢工/产量… 命中文档获得检索加分

回答策略：**答案只从检索证据中抽取/聚合**（价格题聚合数值序列给出最新收盘+区间涨跌；文本题给出 top-k 证据摘要+原文链接），因此 faithfulness 由构造保证，且每条结论可溯源。

### `GET /health` · `GET /stats` · `GET /docs`
存活检查、分源计数、Swagger 交互文档。

## Current corpus (this build)

| Source | Site | Records | Window |
|---|---|---:|---|
| news | mining.com | 222 | 近 30+ 天（2026-07-14 → 2026-08-17） |
| policy | regcc.cn + mnr.gov.cn | 61 | 深历史 + 近期（官网发布频率天然有限，见 DATA_NOTES §1/§5） |
| price | eastmoney(主) / sina(备) | 1430 | 约 90–230 个交易日，8 条序列 |
| **合计** | | **1713** | |

## Evaluation

`eval/ground_truth.jsonl`：20 条问题（news/policy/price 三类混合，含时间窗、品种、市场限定），每条带 `evidence_ids`（入库记录主键）与参考答案，锚定真实入库记录（`scripts/build_ground_truth.py` 可再生成）。`python -m eval.run_eval` 走与 API 完全相同的代码路径，实测输出：

| Metric | Definition | Result |
|---|---|---|
| recall@5 | gold 证据文档是否落在 top-5 | **95.0%（19/20）** |
| faithfulness | 回答内容 token 被证据覆盖的比例（抽取式构造应接近 1） | **91.3%** |
| answer F1 | 与参考答案的词面重合（仅辅助参考） | 0.074 |

说明：唯一 recall miss 为跨语言检索场景（中文问句命中英文 copper 新闻，被相邻的贵金属新闻挤出 top-5）；answer F1 偏低是因为抽取式回答输出的是带引用的多条证据列表，而参考答案是单句，token 精确率被稀释——任务关注的两项指标（recall@5 与 faithfulness）如上。详见 `eval/results.json` 逐题明细。

## Engineering notes

* **幂等**：记录主键确定性（sha1），存储层 `INSERT OR REPLACE` upsert，重复运行不产生脏数据。
* **混合检索**：价格类问题走结构化通道（序列/日期精确过滤 + 按新到序），文本题走过滤向量检索 + 关键词重排——"最新价"这类嵌入无法区分的语义由结构化层兜底（`serve/retrieval.py`）。
* **礼貌抓取**：统一 UA、per-host 限速（默认 1s）、指数退避+抖动重试、超时控制（`pipeline/net.py`）；东财被限流时自动回退新浪期货接口。
* **去重两层**：canonical-URL + SHA1 精确层；MinHash(64)-LSH(16×4) 近似层，跨站转载稿可识别（本次新闻源去重命中 66 条）。价格条按（序列,日期）精确键，不走文本去重层（相邻同价 K 线标题相同会误杀）。
* **原始留痕**：每次运行全量记录落 `data/raw/*.jsonl`（git-ignore），支持 `python -m pipeline.cli replay --archive <file>` 离线重放。
* **配置驱动**：站点/栏目/行情 secid/限速/窗口全部在 `config/sources.yaml`，采集器零硬编码。
* **测试**：去重、清洗、意图解析、指标、schema、存储层共 35 个单测全绿；`ruff` lint 通过。
* **数据源偏差**：S&P RSS 403、DISR 网络阻断、上海钢联付费墙等处理方式与证据见 `DATA_NOTES.md §1/§7`。

## Environment verified on

Windows 10 (19045) · Python 3.12.7 · onnxruntime 1.19.2（1.29 在该机型存在 DLL 初始化问题，已在 pyproject 固定版本）· ONNX 单线程推理（该机型多线程段错误）· 模型下载经 gitee/hf-mirror 镜像自动回退
