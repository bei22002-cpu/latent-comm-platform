from __future__ import annotations

import hashlib
import time
from dataclasses import dataclass, field
from typing import Any, Callable


def _stable_u64(*parts: str) -> int:
    h = hashlib.sha256("|".join(parts).encode("utf-8")).digest()
    return int.from_bytes(h[:8], "big")


@dataclass
class FaultPlan:
    """
    Deterministic, bounded fault injection plan keyed by (seed, site, counter).
    """

    seed: str
    max_faults: int = 3
    faults_emitted: int = 0
    counters: dict[str, int] = field(default_factory=dict)

    def should_fault(self, site: str, *, probability: float = 0.25) -> bool:
        if self.faults_emitted >= self.max_faults:
            return False
        c = self.counters.get(site, 0) + 1
        self.counters[site] = c
        u = _stable_u64(self.seed, site, str(c))
        p = (u % 10_000) / 10_000.0
        if p < max(0.0, min(1.0, float(probability))):
            self.faults_emitted += 1
            return True
        return False


class InjectedFault(RuntimeError):
    def __init__(self, site: str, detail: str) -> None:
        super().__init__(f"{site}: {detail}")
        self.site = site
        self.detail = detail


def inject_or_timeout(plan: FaultPlan, site: str, *, probability: float = 0.25, timeout_sec: float = 0.05) -> None:
    if plan.should_fault(site, probability=probability):
        time.sleep(max(0.0, float(timeout_sec)))
        raise InjectedFault(site, "timeout")


def inject_or_raise(plan: FaultPlan, site: str, *, probability: float = 0.25, err: str = "disconnect") -> None:
    if plan.should_fault(site, probability=probability):
        raise InjectedFault(site, str(err))


def wrap_callable_with_faults(fn: Callable[..., Any], plan: FaultPlan, site: str, *, probability: float = 0.25) -> Callable[..., Any]:
    def wrapped(*args: Any, **kwargs: Any) -> Any:
        inject_or_raise(plan, site, probability=probability, err="injected")
        return fn(*args, **kwargs)

    return wrapped

