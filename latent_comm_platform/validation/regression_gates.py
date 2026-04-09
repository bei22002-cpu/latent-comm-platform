from __future__ import annotations

from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class GateResult:
    name: str
    passed: bool
    detail: dict[str, Any]


def gate_max_regression_percent(*, name: str, baseline: float, current: float, max_regress_pct: float) -> GateResult:
    b = float(baseline)
    c = float(current)
    maxp = float(max_regress_pct)
    if b <= 0.0:
        return GateResult(name=name, passed=True, detail={"baseline": b, "current": c, "note": "baseline<=0"})
    regress = ((c - b) / b) * 100.0
    return GateResult(name=name, passed=bool(regress <= maxp), detail={"baseline": b, "current": c, "regress_pct": regress, "max": maxp})


def gate_max_count(*, name: str, count: int, max_allowed: int) -> GateResult:
    c = int(count)
    m = int(max_allowed)
    return GateResult(name=name, passed=bool(c <= m), detail={"count": c, "max": m})


def summarize_gates(results: list[GateResult]) -> dict[str, Any]:
    passed = sum(1 for r in results if r.passed)
    total = len(results)
    return {"passed": passed, "total": total, "all_passed": bool(passed == total), "results": [r.__dict__ for r in results]}

