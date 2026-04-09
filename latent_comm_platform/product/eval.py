from __future__ import annotations

import time
from dataclasses import dataclass
from typing import Any

from .adapter import ProductTaskSpec, build_task_spec, plan_changes


@dataclass(frozen=True)
class EvalResult:
    mode: str  # baseline|runtime
    ok: bool
    latency_ms: float
    model_calls: int
    files_planned: int

    def to_dict(self) -> dict[str, Any]:
        return {
            "mode": self.mode,
            "ok": self.ok,
            "latency_ms": self.latency_ms,
            "model_calls": self.model_calls,
            "files_planned": self.files_planned,
        }


def _baseline_single_model_call(spec: ProductTaskSpec) -> list[dict[str, Any]]:
    # Deterministic baseline: assume 1 model call, produce no structured changes.
    # This is intentionally minimal for MVP evaluation wiring.
    _ = spec
    return []


def eval_compare(
    *,
    request: str,
    file_path: str | None,
    file_text: str | None,
) -> dict[str, Any]:
    spec = build_task_spec(request, file_path=file_path)

    t0 = time.perf_counter()
    base_changes = _baseline_single_model_call(spec)
    t1 = (time.perf_counter() - t0) * 1000.0
    baseline = EvalResult(mode="baseline", ok=True, latency_ms=t1, model_calls=1, files_planned=len(base_changes))

    t2s = time.perf_counter()
    planned = plan_changes(spec, file_text=file_text)
    t2 = (time.perf_counter() - t2s) * 1000.0
    runtime = EvalResult(mode="runtime", ok=True, latency_ms=t2, model_calls=0, files_planned=len(planned))

    return {"task_type": spec.task_type, "baseline": baseline.to_dict(), "runtime": runtime.to_dict()}

