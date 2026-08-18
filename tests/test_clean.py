from pipeline.clean import clean_article_text, clean_title, normalize_ws


def test_normalize_ws_fullwidth_and_nbsp():
    assert normalize_ws("a\u3000b\u00a0c\n\n\n\nd") == "a b c\n\nd"


def test_strip_boilerplate_lines():
    text = "正文第一行\n版权所有 不得转载\n正文第二行\nClick to read more 推荐阅读"
    out = clean_article_text(text)
    assert "正文第一行" in out and "正文第二行" in out
    assert "版权" not in out and "推荐阅读" not in out


def test_truncate():
    out = clean_article_text("字" * 9000, max_chars=100)
    assert len(out) <= 101 and out.endswith("…")


def test_clean_title_strips_source_suffix():
    assert clean_title("Lithium prices surge - Mining.com") == "Lithium prices surge"
    assert clean_title("稀土出口新规发布_自然资源部") == "稀土出口新规发布"
