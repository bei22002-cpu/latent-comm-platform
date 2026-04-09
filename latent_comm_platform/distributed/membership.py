from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any, Literal

from .cluster_registry import WorkerCapabilities

MemberStatus = Literal["joining", "active", "draining", "offline", "rejected"]


@dataclass
class ClusterMember:
    worker_id: str
    host: str
    port: int
    schema_bundle: dict[str, str] = field(default_factory=dict)
    capabilities: WorkerCapabilities = field(default_factory=WorkerCapabilities)
    joined_at_mono: float = 0.0
    last_heartbeat_mono: float = 0.0
    status: MemberStatus = "joining"
    failure_count: int = 0
    assigned_work_units: set[str] = field(default_factory=set)  # correlation_ids
    cache_summary_version: int = 0
    reject_code: str | None = None
    reject_detail: str | None = None


@dataclass
class MembershipState:
    """
    Coordinator-side cluster membership state.

    Determinism rules:
    - All transitions are explicit methods.
    - Routing/tie-break must never depend on timestamps; time is metadata only.
    """

    members: dict[str, ClusterMember] = field(default_factory=dict)

    def get(self, worker_id: str) -> ClusterMember | None:
        return self.members.get(worker_id)

    def list_ids(self) -> list[str]:
        return sorted(self.members.keys())

    def register_member(
        self,
        worker_id: str,
        *,
        host: str,
        port: int,
        schema_bundle: dict[str, str],
        capabilities: WorkerCapabilities,
        cache_summary_version: int = 0,
        now_mono: float | None = None,
    ) -> ClusterMember:
        """
        Register or refresh a member as `joining`.
        Safe to call repeatedly; overwrites host/port/caps/schema deterministically.
        """

        now = time.monotonic() if now_mono is None else float(now_mono)
        m = ClusterMember(
            worker_id=str(worker_id),
            host=str(host),
            port=int(port),
            schema_bundle=dict(schema_bundle),
            capabilities=capabilities,
            joined_at_mono=now,
            last_heartbeat_mono=now,
            status="joining",
            failure_count=0,
            assigned_work_units=set(),
            cache_summary_version=int(cache_summary_version),
        )
        self.members[m.worker_id] = m
        return m

    def activate_member(self, worker_id: str, *, now_mono: float | None = None) -> None:
        m = self.members.get(worker_id)
        if m is None:
            return
        if m.status in {"rejected"}:
            return
        now = time.monotonic() if now_mono is None else float(now_mono)
        m.status = "active"
        m.last_heartbeat_mono = now

    def mark_member_draining(self, worker_id: str) -> None:
        m = self.members.get(worker_id)
        if m is None:
            return
        if m.status in {"rejected", "offline"}:
            return
        m.status = "draining"

    def mark_member_offline(self, worker_id: str) -> None:
        m = self.members.get(worker_id)
        if m is None:
            return
        if m.status == "rejected":
            return
        m.status = "offline"
        m.assigned_work_units.clear()

    def reject_member(self, worker_id: str, *, code: str, detail: str) -> None:
        m = self.members.get(worker_id)
        if m is None:
            # Rejection may happen before full registration in some flows.
            m = ClusterMember(worker_id=str(worker_id), host="", port=0)
            self.members[m.worker_id] = m
        m.status = "rejected"
        m.reject_code = str(code)
        m.reject_detail = str(detail)
        m.assigned_work_units.clear()

    def heartbeat(self, worker_id: str, *, now_mono: float | None = None) -> None:
        m = self.members.get(worker_id)
        if m is None:
            return
        if m.status in {"offline", "rejected"}:
            return
        now = time.monotonic() if now_mono is None else float(now_mono)
        m.last_heartbeat_mono = now

    def assign(self, worker_id: str, correlation_id: str) -> None:
        m = self.members.get(worker_id)
        if m is None:
            return
        if m.status != "active":
            return
        m.assigned_work_units.add(str(correlation_id))

    def complete(self, worker_id: str, correlation_id: str) -> None:
        m = self.members.get(worker_id)
        if m is None:
            return
        m.assigned_work_units.discard(str(correlation_id))

    def record_failure(self, worker_id: str) -> None:
        m = self.members.get(worker_id)
        if m is None:
            return
        m.failure_count += 1

    def snapshot_counts(self) -> dict[str, int]:
        total = len(self.members)
        active = sum(1 for m in self.members.values() if m.status == "active")
        draining = sum(1 for m in self.members.values() if m.status == "draining")
        offline = sum(1 for m in self.members.values() if m.status == "offline")
        rejected = sum(1 for m in self.members.values() if m.status == "rejected")
        joining = sum(1 for m in self.members.values() if m.status == "joining")
        return {
            "total": total,
            "joining": joining,
            "active": active,
            "draining": draining,
            "offline": offline,
            "rejected": rejected,
        }

    def active_worker_ids(self) -> list[str]:
        return sorted([m.worker_id for m in self.members.values() if m.status == "active"])

