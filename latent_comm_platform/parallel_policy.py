# Copyright (c) 2026 John Beimfohr. All rights reserved.
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Literal

from .task_graph import TaskDAG

ScheduleMode = Literal["parallel", "sequential"]


@dataclass
class ParallelPolicy:
    """
    Choose parallel vs sequential DAG execution using lightweight heuristics (no training).
    """

    atom_threshold: int = 28
    latency_pressure_ms: float = 800.0
    min_tasks_for_history: int = 8

    def decide(
        self,
        dag: TaskDAG,
        *,
        atom_count: int,
        metrics: dict[str, Any],
        force_parallel_capable: bool = True,
    ) -> ScheduleMode:
        if not force_parallel_capable or not dag.has_parallel_fanout():
            # Caller uses linear graph — sequential.
            return "sequential"
        if atom_count >= self.atom_threshold:
            return "parallel"
        msgs = int(metrics.get("messages", 0) or 0)
        lat = float(metrics.get("avg_latency_ms", 0) or 0)
        if msgs >= self.min_tasks_for_history and lat >= self.latency_pressure_ms:
            return "parallel"
        return "sequential"
