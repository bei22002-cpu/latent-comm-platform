# Copyright (c) 2026 John Beimfohr. All rights reserved.
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any

from .protocol import AgentMessage


@dataclass
class TaskMetrics:
    bytes_total: int = 0
    atoms_total: int = 0
    messages: int = 0
    successes: int = 0
    failures: int = 0
    tasks_submitted: int = 0
    latencies_ms: list[float] = field(default_factory=list)
    # LLM
    llm_calls: int = 0
    llm_failures: int = 0
    llm_timeouts: int = 0
    llm_skipped: int = 0
    llm_latencies_ms: list[float] = field(default_factory=list)
    # Phase 16 — model effects
    model_calls_declared: int = 0
    model_calls_executed: int = 0
    model_calls_replayed: int = 0
    model_calls_cached: int = 0
    model_call_failures: int = 0
    model_call_effects_blocked: int = 0
    # Phase 17 — capability + policy
    capabilities_declared: int = 0
    policy_checks: int = 0
    policy_denies: int = 0
    policy_requires_approval: int = 0
    approvals_requested: int = 0
    approvals_denied: int = 0
    speculative_policy_blocks: int = 0
    # Perf advisories (counts)
    advisory_bytes_over: int = 0
    advisory_atoms_over: int = 0

    def record_message(self, msg: AgentMessage) -> None:
        self.messages += 1
        est = len(msg.sender) + len(msg.receiver) + len(msg.task_id) + 64
        if msg.embedding:
            est += 4 * len(msg.embedding)
        if msg.crp is not None:
            est += 24 * len(msg.crp.atoms)
            self.atoms_total += len(msg.crp.atoms)
        self.bytes_total += est

    def record_task_submitted(self) -> None:
        self.tasks_submitted += 1

    def record_perf_advisory(self, *, bytes_est: int, atoms: int, limits: tuple[int, int]) -> None:
        b_lim, a_lim = limits
        if bytes_est > b_lim:
            self.advisory_bytes_over += 1
        if atoms > a_lim:
            self.advisory_atoms_over += 1

    def record_llm(self, *, ok: bool, latency_ms: float, timeout: bool = False) -> None:
        self.llm_calls += 1
        if timeout:
            self.llm_timeouts += 1
        if not ok:
            self.llm_failures += 1
        self.llm_latencies_ms.append(latency_ms)

    def record_llm_skipped(self) -> None:
        self.llm_skipped += 1

    def record_model_call_declared(self) -> None:
        self.model_calls_declared += 1

    def record_model_call_executed(self) -> None:
        self.model_calls_executed += 1

    def record_model_call_replayed(self) -> None:
        self.model_calls_replayed += 1

    def record_model_call_cached(self) -> None:
        self.model_calls_cached += 1

    def record_model_call_failed(self) -> None:
        self.model_call_failures += 1

    def record_model_call_blocked(self) -> None:
        self.model_call_effects_blocked += 1

    def record_capability_declared(self) -> None:
        self.capabilities_declared += 1

    def record_policy_check(self) -> None:
        self.policy_checks += 1

    def record_policy_deny(self) -> None:
        self.policy_denies += 1

    def record_policy_requires_approval(self) -> None:
        self.policy_requires_approval += 1

    def record_approval_requested(self) -> None:
        self.approvals_requested += 1

    def record_approval_denied(self) -> None:
        self.approvals_denied += 1

    def record_speculative_policy_block(self) -> None:
        self.speculative_policy_blocks += 1

    def finish_task(self, *, success: bool, start_mono: float) -> None:
        if success:
            self.successes += 1
        else:
            self.failures += 1
        self.latencies_ms.append((time.perf_counter() - start_mono) * 1000.0)

    def snapshot(self) -> dict[str, Any]:
        lat = self.latencies_ms
        avg_lat = sum(lat) / len(lat) if lat else 0.0
        llm_lat = self.llm_latencies_ms
        avg_llm = sum(llm_lat) / len(llm_lat) if llm_lat else 0.0
        llm_frac = (self.llm_calls / self.tasks_submitted) if self.tasks_submitted else 0.0
        denom = (self.model_calls_executed + self.model_calls_cached + self.model_calls_replayed)
        cache_hit_rate = (self.model_calls_cached / denom) if denom else 0.0
        return {
            "bytes_total": self.bytes_total,
            "atoms_total": self.atoms_total,
            "atoms_per_message_avg": (self.atoms_total / self.messages) if self.messages else 0.0,
            "bytes_per_message_avg": (self.bytes_total / self.messages) if self.messages else 0.0,
            "messages": self.messages,
            "tasks_submitted": self.tasks_submitted,
            "successes": self.successes,
            "failures": self.failures,
            "avg_latency_ms": avg_lat,
            "llm_calls": self.llm_calls,
            "llm_failures": self.llm_failures,
            "llm_timeouts": self.llm_timeouts,
            "llm_skipped": self.llm_skipped,
            "llm_avg_latency_ms": avg_llm,
            "llm_calls_per_task_avg": llm_frac,
            "model_calls_declared": self.model_calls_declared,
            "model_calls_executed": self.model_calls_executed,
            "model_calls_replayed": self.model_calls_replayed,
            "model_calls_cached": self.model_calls_cached,
            "model_call_failures": self.model_call_failures,
            "model_call_cache_hit_rate": cache_hit_rate,
            "model_call_effects_blocked": self.model_call_effects_blocked,
            "capabilities_declared": self.capabilities_declared,
            "policy_checks": self.policy_checks,
            "policy_denies": self.policy_denies,
            "policy_requires_approval": self.policy_requires_approval,
            "approvals_requested": self.approvals_requested,
            "approvals_denied": self.approvals_denied,
            "speculative_policy_blocks": self.speculative_policy_blocks,
            "perf_advisory_bytes_over": self.advisory_bytes_over,
            "perf_advisory_atoms_over": self.advisory_atoms_over,
        }
