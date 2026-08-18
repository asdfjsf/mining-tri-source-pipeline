from serve.intent import parse_intent, window_start_ts


def test_parse_chinese_policy_question():
    it = parse_intent("近7天澳洲锂出口政策有何变化？")
    assert it.source == "policy"
    assert it.commodity == "lithium"
    assert it.days == 7
    assert "澳洲" in it.keywords


def test_parse_english_price_question():
    it = parse_intent("What is the copper price trend in the last 3 days?")
    assert it.commodity == "copper"
    assert it.source == "price"
    assert it.days == 3


def test_parse_explicit_date():
    it = parse_intent("2026年8月15日的铁矿石价格是多少")
    assert it.explicit_date == "2026-08-15"
    assert it.commodity == "iron ore"


def test_parse_market_hint():
    it = parse_intent("沪铜最近一周价格")
    assert it.market == "SHFE"
    assert it.commodity == "copper"
    assert it.days == 7


def test_parse_lme_hint():
    it = parse_intent("LME nickel price today")
    assert it.market == "LME"
    assert it.commodity == "nickel"
    assert it.days == 1


def test_no_time_returns_none():
    it = parse_intent("稀土行业最新政策")
    assert it.days is None and it.explicit_date is None
    assert it.source == "policy"
    assert it.commodity == "rare earth"


def test_window_start_ts():
    ts = window_start_ts(7, None)
    assert ts is not None and ts > 0
    assert window_start_ts(None, None) is None
