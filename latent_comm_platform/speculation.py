# Copyright (c) 2026 John Beimfohr. All rights reserved.
from __future__ import annotations

import hashlib
import time
from dataclasses import dataclass, field
from typing import Any, Literal


BranchStatus = Literal["pending", "running", "committed", "discarded"]


@dataclass(frozen=True)
class SpeculativeBranch:
    branch_id: str
    parent_node_id: str
    hypothesis_signature: str
    predicted_probability: float
    resource_budget_ms: int
    status: BranchStatus = "pending"


def _stable_prob(*parts: str) -> float:
    h = hashlib.sha256("|".join(parts).encode("utf-8")).digest()
    # 0..1 deterministic
    return int.from_bytes(h[:8], "big") / float(2**64 - 1)


def hypothesis_signature(*, task_id: str, parent_node_id: str, plan_fp: str, salt: str) -> str:
    return hashlib.sha256(f"{task_id}|{parent_node_id}|{plan_fp}|{salt}".encode("utf-8")).hexdigest()


@dataclass
class SpeculationManager:
    settings: Any
    branches_created: int = 0
    branches_committed: int = 0
    branches_discarded: int = 0
    replans_triggered: int = 0
    replans_successful: int = 0
    speculation_time_wasted_ms: float = 0.0
    speculation_time_saved_ms: float = 0.0
    branches_promoted: int = 0
    failed_commit_retries: int = 0
    replans_after_failed_commit: int = 0

    active: dict[str, SpeculativeBranch] = field(default_factory=dict)  # branch_id -> branch

    @staticmethod
    def score_branch(meta: dict[str, Any]) -> tuple[int, float, int, str]:
        """
        Deterministic score tuple (higher is better), per Phase 14 rules:
        - status priority: success > partial > failed > blocked
        - then higher confidence if present
        - then lower estimated cost if present
        - then lexicographic branch_id tie-break
        """

        status = str(meta.get("status", "")).lower()
        # Map statuses to priority buckets.
        status_pri = {
            "ok": 3,
            "success": 3,
            "partial": 2,
            "failed": 1,
            "timeout": 1,
            "blocked": 0,
        }.get(status, 2)
        conf = meta.get("confidence")
        try:
            conf_f = float(conf) if conf is not None else -1.0
        except Exception:
            conf_f = -1.0
        cost = meta.get("estimated_cost")
        try:
            cost_i = int(cost) if cost is not None else 2**31 - 1
        except Exception:
            cost_i = 2**31 - 1
        bid = str(meta.get("branch_id", ""))
        # Higher status/conf is better; lower cost is better → invert cost.
        return (int(status_pri), float(conf_f), -int(cost_i), bid)

    def create_branches(
        self,
        *,
        task_id: str,
        parent_node_id: str,
        plan_fp: str,
    ) -> list[SpeculativeBranch]:
        if not getattr(self.settings, "speculation_enable", False):
            return []
        max_b = max(0, int(getattr(self.settings, "speculation_max_branches", 0)))
        if max_b <= 0:
            return []
        budget_ms = max(0, int(getattr(self.settings, "speculation_budget_ms", 0)))
        thr = float(getattr(self.settings, "speculation_branch_prob_threshold", 0.0))
        out: list[SpeculativeBranch] = []
        for i in range(max_b):
            salt = f"b{i}"
            hs = hypothesis_signature(task_id=task_id, parent_node_id=parent_node_id, plan_fp=plan_fp, salt=salt)
            p = _stable_prob(task_id, parent_node_id, plan_fp, salt)
            if p < thr:
                continue
            bid = f"{parent_node_id}~spec~{i}~{hs[:8]}"
            b = SpeculativeBranch(
                branch_id=bid,
                parent_node_id=parent_node_id,
                hypothesis_signature=hs,
                predicted_probability=p,
                resource_budget_ms=budget_ms,
                status="pending",
            )
            out.append(b)
        out.sort(key=lambda b: (-(b.predicted_probability), b.branch_id))
        for b in out:
            self.active[b.branch_id] = b
            self.branches_created += 1
        return out

    def schedule_branches(self, branches: list[SpeculativeBranch]) -> list[SpeculativeBranch]:
        # Deterministic: pick top-K by probability, then branch_id.
        k = max(1, int(getattr(self.settings, "speculation_max_concurrent", 1)))
        chosen = sorted(branches, key=lambda b: (-(b.predicted_probability), b.branch_id))[:k]
        return chosen

    def commit_branch(self, branch_id: str) -> None:
        b = self.active.get(branch_id)
        if b is None:
            return
        self.active[branch_id] = SpeculativeBranch(**{**b.__dict__, "status": "committed"})  # type: ignore[arg-type]
        self.branches_committed += 1

    def discard_branch(self, branch_id: str) -> None:
        b = self.active.get(branch_id)
        if b is None:
            return
        self.active[branch_id] = SpeculativeBranch(**{**b.__dict__, "status": "discarded"})  # type: ignore[arg-type]
        self.branches_discarded += 1


@dataclass(frozen=True)
class PromotionPolicy:
    promote_partial: bool = False

    def promotable_statuses(self) -> set[str]:
        s = {"ok", "success"}
        if self.promote_partial:
            s.add("partial")
        return s

