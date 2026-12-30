# Copyright (c) 2026 John Beimfohr. All rights reserved.
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from .config import Settings


@dataclass
class Autotuner:
    """
    Propose parameter adjustments from live metrics (advisory; Settings stays immutable).
    Apply suggestions by setting env vars on restart or via a custom runtime layer.
    """

    def suggest(self, settings: Settings, metrics: dict[str, Any]) -> dict[str, Any]:
        out: dict[str, Any] = {}
        lat = float(metrics.get("avg_latency_ms", 0) or 0)
        sr = 0.0
        s, f = int(metrics.get("successes", 0)), int(metrics.get("failures", 0))
        if s + f > 0:
            sr = s / (s + f)

        if lat > 1200:
            out["hint_crp_max_atoms"] = max(16, settings.crp_max_atoms - 8)
            out["hint_dag_max_concurrent"] = min(16, settings.dag_max_concurrent + 2)
        elif lat < 150 and s + f > 5 and sr > 0.9:
            out["hint_crp_max_atoms"] = min(128, settings.crp_max_atoms + 4)

        llm_frac = float(metrics.get("llm_calls_per_task_avg", 0) or 0)
        if llm_frac > settings.perf_target_llm_task_fraction * 1.5:
            out["hint_confidence_floor"] = min(0.75, settings.confidence_floor + 0.05)
        elif llm_frac < settings.perf_target_llm_task_fraction * 0.5 and s + f > 10:
            out["hint_confidence_floor"] = max(0.25, settings.confidence_floor - 0.03)

        if sr < 0.5 and s + f >= 6:
            out["hint_llm_enable"] = True
            out["note"] = "low_success_rate_consider_llm_translator"

        return out
