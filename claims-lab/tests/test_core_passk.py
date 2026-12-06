from claims_lab.core.passk import pass_at_k


def test_pass_at_k():
    r = pass_at_k({"a": [True] * 5, "b": [True, False, True, True, True]})
    assert r["pass^k"] == 0.5 and r["pass@1"] == 0.9


def test_all_fail():
    assert pass_at_k({"a": [False, False]}) == {"pass@1": 0.0, "pass^k": 0.0}
