# DATA_NOTES.md — Schema, Fields, Primary Keys & Dedup Strategy

> Companion to the `pipeline/` implementation. Everything described here is
> enforced by code (`pipeline/models.py`, `pipeline/dedup.py`,
> `pipeline/store.py`) and covered by unit tests in `tests/`.

## 1. Sources actually collected (and deviations from the brief)

| # | Brief source | Collected as | Status / evidence |
|---|---|---|---|
| 1 | mining.com / S&P Global Mining (RSS) | **mining.com RSS** (`/feed/?paged=N`) + per-article full text via trafilatura | ✅ ~36 items/page. **S&P Global RSS returned HTTP 403 (bot-blocked)** from this network, so mining.com is used as the brief allows either ("RSS 都给"). |
| 2 | 中国稀土集团官网 / DISR Critical Minerals Strategy | **regcc.cn (中国稀土集团官网)** all categories + supplementary **mnr.gov.cn (自然资源部要闻, keyword-filtered)** | ✅ regcc.cn reachable. Note: the often-quoted domain `chinarec.com.cn` is **suspended** ("站点已暂停"), the live official site is `www.regcc.cn`. **DISR (industry.gov.au) is unreachable from this network (connection reset / geo-block)** — documented, and per the brief's either/or the Chinese official site is used. |
| 3 | LME 铜锌镍 + SHFE 锂 + 上海钢联铁矿石 | **Eastmoney delayed kline API**: LME Cu/Zn/Ni (综合/3-month), SHFE 沪铜(主力), GFEX 碳酸锂(主力), DCE 铁矿石(主力) | ✅ Two corrections vs the brief: (a) lithium futures trade on **GFEX, not SHFE**; (b) Mysteel/上海钢联 is **paywalled**, so DCE iron-ore futures daily settlement is used as the public substitute. LME official site sits behind Cloudflare (403), Eastmoney republishes LME delayed quotes. |

Raw crawl output is archived per run under `data/raw/*.jsonl` (git-ignored) for audit/replay.

## 2. Canonical record schema

One flat record type for all three sources — `pipeline/models.py :: Record` (pydantic-validated):

| Field | Type | Description |
|---|---|---|
| `id` | str | Primary key. SHA-1, deterministic (see §3). |
| `source` | enum | `news` \| `policy` \| `price` |
| `source_site` | str | `mining.com` / `regcc.cn` / `mnr.gov.cn` / `eastmoney` |
| `url` | str | Canonical article URL; for price bars a canonical quote-page URL of the series |
| `title` | str | Cleaned title (source suffixes stripped) |
| `content` | str | Article body (trafilatura/BS4 extracted, boilerplate stripped, ≤6000 chars) or price-bar summary sentence |
| `published_at` | str | ISO-8601 UTC (`YYYY-MM-DDTHH:MM:SSZ`); price bars = trading date 00:00 +08:00 converted to UTC |
| `collected_at` | str | ISO-8601 UTC ingest timestamp |
| `lang` | str | `en` / `zh` |
| `meta` | dict | Source-specific extras (see below) |

### `meta` by source

* `news`: `feed_tags`
* `policy`: `category` (e.g. 产业动态 / 公司公告 / 自然资源部-要闻)
* `price`: `commodity` (copper/zinc/nickel/lithium/iron ore), `market` (LME/SHFE/GFEX/DCE), `name_cn`, `unit` (USD/t or CNY/t), `series` (secid), `date`, `open`, `close`, `high`, `low`, `volume`, `amount`

### Vector-store metadata (ChromaDB, filterable)

`source`, `source_site`, `title`, `url`, `published_at`, `published_ts` (float epoch), `lang`, and for price records `commodity`, `market`, `close`, `unit`.

## 3. Primary key strategy

```
id = sha1( source_site | url )                          # news / policy
id = sha1( source_site | url | date | series )          # price bars
```

* Deterministic → re-running ingestion is **idempotent** (ChromaDB `upsert` by id).
* Price bars are keyed by (series, date) so the same trading day never duplicates.
* URL component is canonicalized first (§4), so `?utm_*` reposts of the same article collapse to one key.

## 4. Dedup strategy (two layers)

Implemented in `pipeline/dedup.py`, exercised in `tests/test_dedup.py`.

**Layer 1 — exact.**
1. *Canonical URL*: lowercase host, strip `www.`, drop fragment and tracking params (`utm_*`, `fbclid`, `gclid`, `spm`, …), sort remaining query params, trim trailing slash.
2. *Content fingerprint*: SHA-1 of whitespace-stripped lowercased text. Catches identical bodies re-posted under different URLs.

**Layer 2 — near-duplicate (MinHash-LSH).**
* Character 4-gram shingles over normalized text → 64-permutation MinHash signature (deterministic universal hashing, Mersenne prime modulus).
* LSH index: 16 bands × 4 rows; candidate pairs verified with estimated Jaccard ≥ 0.5.
* Purpose: catches cross-portal reposts whose titles/leads overlap heavily but are not byte-identical.
* Price bars bypass the fuzzy layer (they are keyed exactly by series+date and consecutive bars are deliberately similar); news/policy go through both layers.

Counters are reported at the end of every run (`dedup_stats` in the ingest summary).

## 5. Volume & window

* Config: `config/sources.yaml` → `run.window_days: 30`, `run.price_history_days: 90`, `run.max_records_per_source: 1500`.
* News: mining.com RSS paginated back ~30 days (8 pages × 36), full text fetched via trafilatura for up to 260 items → **222 unique** after dedup (66 near-dup reposts dropped).
* Policy: regcc.cn 3 categories × up to 3 list pages each; mnr.gov.cn up to 6 list pages, filtered by mineral keywords → **61 records**. Policy publishing is low-frequency by nature — a corporate/government official site does not emit 200 policy items in 30 days; we therefore collect deep history rather than padding with junk, and state counts honestly in `README.md`.
* Price: eastmoney kline (primary) with automatic **Sina futures fallback** when the primary is rate-limited/blocked → **1430 bars** across 8 series (LME Cu/Zn/Ni delayed composite; SHFE Cu/Zn/Ni; GFEX lithium carbonate; DCE iron ore), giving `/query` enough depth for "近7天走势" style questions.
* **Total in store: 1713 records** (news 222 / policy 61 / price 1430).

## 6. Embeddings & index

* Model: `sentence-transformers/paraphrase-multilingual-MiniLM-L12-v2` via **FastEmbed (ONNX, quantised)** — fully local, zh+en multilingual, no API key.
* Index: **FAISS `IndexFlatIP` over L2-normalised vectors = exact cosine similarity**, paired with a **SQLite** metadata table (`pipeline/store.py`). At ~10³ documents exact search is <10ms and removes ANN recall loss from the evaluation entirely.
* Filtering (`source` / `commodity` / `market` / `published_ts >= …` and `$and` combinations) is compiled to whitelisted SQL by `_compile_where` — the same dict shape ChromaDB uses, so query code stays portable.
* Embedding input = `title + content[:1200]`; price bars are rendered as rich natural-language sentences so semantic price queries hit them. Vectors are persisted as BLOBs in SQLite; the FAISS index rebuilds from them on load (single embedding pass, idempotent).
* Model download is mirror-aware: official HuggingFace hub is probed first; on CN networks it falls back through `hf-api.gitee.com` then `hf-mirror.com` (see `pipeline/embed.py`). Override with `HF_ENDPOINT`.
* Windows note: `onnxruntime` is pinned to 1.19.2 (1.29 fails DLL init on some Win10 builds) and ONNX inference runs single-threaded (`vector.threads: 1`) because multi-threaded inference segfaults on this test machine.
* Why not ChromaDB: its 1.5.x rust core segfaulted repeatedly on this Windows machine (verified across fresh/corrupt stores and minimal reproducers); FAISS+SQLite uses long-lived components with prebuilt wheels.

## 7. Known limitations (honest list)

1. LME prices are delayed composite (综合/3-month) quotes republished by Eastmoney, not official settlement prices (Cloudflare blocks lme.com).
2. SHFE-only zinc/nickel domestic series are not included (LME covers the brief's 铜锌镍 requirement; 沪铜 is added as a domestic benchmark).
3. Policy volume is bounded by the official sites' output rate; the 200-per-source target of the brief is physically unreachable for policy sources within 30 days.
4. `published_at` for regcc items occasionally falls back to month precision when the article page omits a full date.
