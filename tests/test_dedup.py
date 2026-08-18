from pipeline.dedup import DedupIndex, canonical_url, content_fingerprint


def test_canonical_url_strips_tracking_and_case():
    a = canonical_url("https://WWW.Mining.com/Article/123/?utm_source=twitter&utm_campaign=x&id=9")
    b = canonical_url("https://mining.com/Article/123?id=9#comments")
    assert a == b


def test_content_fingerprint_ignores_whitespace_case():
    assert content_fingerprint("Copper Rally Continues") == content_fingerprint("copper\n rally   continues")


def test_exact_url_duplicate():
    idx = DedupIndex()
    assert idx.is_duplicate("https://a.com/x?utm_source=a", "text one here")[0] is False
    dup, reason = idx.is_duplicate("https://a.com/x?utm_source=b", "totally different text")
    assert dup and reason == "exact_url"


def test_exact_content_duplicate():
    idx = DedupIndex()
    assert idx.is_duplicate("https://a.com/1", "相同的正文内容测试")[0] is False
    dup, reason = idx.is_duplicate("https://b.com/2", "相同的正文内容测试")
    assert dup and reason == "exact_content"


def test_near_duplicate_detected():
    idx = DedupIndex()
    original = (
        "澳大利亚政府今日宣布将对关键矿产出口实施新的审查机制，涉及锂、稀土等战略资源，"
        "市场预计此举将影响全球供应链格局，相关矿业公司股价出现波动。"
    )
    repost = (
        "澳大利亚政府今日宣布将对关键矿产出口实施新的审查机制，涉及锂、稀土等战略资源，"
        "市场预计此举将影响全球供应链格局，相关矿业公司股价出现明显波动。"
    )
    assert idx.is_duplicate("https://site-a.com/news/1", original)[0] is False
    dup, reason = idx.is_duplicate("https://site-b.com/repost/1", repost)
    assert dup and reason == "near_dup"


def test_distinct_documents_kept():
    idx = DedupIndex()
    assert idx.is_duplicate("https://a.com/1", "智利铜矿罢工进入第三天，产量受到影响")[0] is False
    dup, _ = idx.is_duplicate("https://a.com/2", "上海期货交易所铜价今日收盘上涨百分之二")
    assert dup is False
    assert idx.stats["seen"] == 2
