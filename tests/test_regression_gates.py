from __future__ import annotations

from latent_comm_platform.validation.regression_gates import gate_max_count, gate_max_regression_percent, summarize_gates


def test_gate_max_regression_percent() -> None:
    r = gate_max_regression_percent(name="lat", baseline=100.0, current=105.0, max_regress_pct=10.0)
    assert r.passed is True
    r2 = gate_max_regression_percent(name="lat", baseline=100.0, current=120.0, max_regress_pct=10.0)
    assert r2.passed is False


def test_gate_max_count() -> None:
    r = gate_max_count(name="mismatch", count=1, max_allowed=2)
    assert r.passed is True
    r2 = gate_max_count(name="mismatch", count=3, max_allowed=2)
    assert r2.passed is False


def test_summarize_gates() -> None:
    s = summarize_gates([gate_max_count(name="a", count=0, max_allowed=0), gate_max_count(name="b", count=1, max_allowed=0)])
    assert s["total"] == 2
    assert s["all_passed"] is False

