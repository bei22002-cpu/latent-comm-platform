# Copyright (c) 2026 John Beimfohr. All rights reserved.
from __future__ import annotations

import math
from dataclasses import dataclass, field
from typing import Any, Callable

from .crp_executor import ExecutionContext, ExecutionResult


@dataclass
class VMProfiler:
    """
    Tracks bytecode hash execution frequency and time; marks hot sequences and stores JIT callables.
    All optional; gated by settings on the orchestrator / executor.
    """

    hot_min_executions: int = 5
    hot_top_percent: float = 10.0
    _exec_count: dict[str, int] = field(default_factory=dict)
    _total_time_ms: dict[str, float] = field(default_factory=dict)
    _instr_total: dict[str, int] = field(default_factory=dict)
    _jit: dict[str, Callable[[ExecutionContext], ExecutionResult]] = field(default_factory=dict)
    _jit_verified: set[str] = field(default_factory=set)
    _jit_plan_fp: dict[str, str] = field(default_factory=dict)
    _jit_blocked: set[str] = field(default_factory=set)
    jit_promotion_count: int = 0
    jit_demotion_count: int = 0
    jit_hit_count: int = 0
    jit_fastpath_mismatches: int = 0

    def record(self, bytecode_hash: str, *, duration_ms: float, instruction_count: int) -> None:
        self._exec_count[bytecode_hash] = self._exec_count.get(bytecode_hash, 0) + 1
        self._total_time_ms[bytecode_hash] = self._total_time_ms.get(bytecode_hash, 0.0) + duration_ms
        self._instr_total[bytecode_hash] = self._instr_total.get(bytecode_hash, 0) + instruction_count

    def is_hot(self, bytecode_hash: str) -> bool:
        c = self._exec_count.get(bytecode_hash, 0)
        if c < 1:
            return False
        if c >= self.hot_min_executions:
            return True
        if not self._exec_count:
            return False
        ranked = sorted(self._exec_count.items(), key=lambda x: x[1], reverse=True)
        n = len(ranked)
        k = max(1, math.ceil(n * (self.hot_top_percent / 100.0)))
        hot_hashes = {h for h, _ in ranked[:k]}
        return bytecode_hash in hot_hashes

    def get_jit(self, bytecode_hash: str) -> Callable[[ExecutionContext], ExecutionResult] | None:
        return self._jit.get(bytecode_hash)

    def is_verified(self, bytecode_hash: str) -> bool:
        return bytecode_hash in self._jit_verified

    def mark_verified(self, bytecode_hash: str) -> None:
        self._jit_verified.add(bytecode_hash)

    def mark_demoted(self, bytecode_hash: str) -> None:
        if bytecode_hash in self._jit:
            self._jit.pop(bytecode_hash, None)
        self._jit_verified.discard(bytecode_hash)
        self.jit_demotion_count += 1

    def is_blocked(self, bytecode_hash: str) -> bool:
        return bytecode_hash in self._jit_blocked

    def store_jit(
        self,
        bytecode_hash: str,
        fn: Callable[[ExecutionContext], ExecutionResult],
        *,
        plan_fingerprint: str | None = None,
    ) -> None:
        self._jit[bytecode_hash] = fn
        if plan_fingerprint is not None:
            self._jit_plan_fp[bytecode_hash] = str(plan_fingerprint)
        self.jit_promotion_count += 1

    def record_jit_hit(self, bytecode_hash: str) -> None:
        if bytecode_hash in self._jit:
            self.jit_hit_count += 1

    def record_mismatch(self, bytecode_hash: str) -> None:
        self.jit_fastpath_mismatches += 1
        self.mark_demoted(bytecode_hash)
        # Deterministic "no-recent-mismatch" requirement: block re-promotion until process restart
        # (advisory; avoids flip-flopping and keeps behavior deterministic).
        self._jit_blocked.add(bytecode_hash)

    def snapshot(self) -> dict[str, Any]:
        return {
            "hashes_tracked": len(self._exec_count),
            "jit_entries": len(self._jit),
            "jit_verified": len(self._jit_verified),
            "jit_promotion_count": int(self.jit_promotion_count),
            "jit_demotion_count": int(self.jit_demotion_count),
            "jit_hit_count": int(self.jit_hit_count),
            "jit_fastpath_mismatches": int(self.jit_fastpath_mismatches),
            "top": sorted(
                (
                    {
                        "bytecode_hash": h,
                        "executions": self._exec_count[h],
                        "total_time_ms": round(self._total_time_ms.get(h, 0.0), 3),
                        "instructions_run": self._instr_total.get(h, 0),
                    }
                    for h in self._exec_count
                ),
                key=lambda x: x["executions"],
                reverse=True,
            )[:16],
        }
