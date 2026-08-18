from eval.metrics import answer_f1, faithfulness, recall_at_k, tokenize


def test_tokenize_mixed():
    toks = tokenize("沪铜 close 109540.5 元")
    assert "沪" in toks and "铜" in toks and "109540.5" in toks and "close" in toks


def test_recall_at_k_hit_and_miss():
    assert recall_at_k(["a", "b", "c"], ["c"]) == 1.0
    assert recall_at_k(["a", "b", "c"], ["z"], k=2) == 0.0
    assert recall_at_k(["a", "b", "c", "d", "e", "z"], ["z"], k=5) == 0.0


def test_faithfulness_grounded_answer():
    evidence = ["2026-08-17 LME copper close 14130.5 USD/t"]
    answer = "LME copper close 14130.5 USD/t"
    assert faithfulness(answer, evidence) == 1.0


def test_faithfulness_partial():
    evidence = ["copper price"]
    score = faithfulness("copper price rose sharply", evidence)
    assert 0.0 < score < 1.0


def test_answer_f1_identical():
    assert answer_f1("铜价上涨", "铜价上涨") == 1.0
