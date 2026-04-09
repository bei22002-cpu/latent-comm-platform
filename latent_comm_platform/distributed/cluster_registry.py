from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any

from ..schema_versions import can_read_version, work_unit_host_bundle


class RegistrationCode:
    """Deterministic registration / schema negotiation outcomes."""

    OK = "OK"
    INCOMPATIBLE_REGISTER_SCHEMA = "INCOMPATIBLE_REGISTER_SCHEMA"
    INCOMPATIBLE_STATE_SCHEMA = "INCOMPATIBLE_STATE_SCHEMA"
    INCOMPATIBLE_BYTECODE_SCHEMA = "INCOMPATIBLE_BYTECODE_SCHEMA"
    INCOMPATIBLE_WORK_UNIT_SCHEMA = "INCOMPATIBLE_WORK_UNIT_SCHEMA"
    UNKNOWN_WORKER = "UNKNOWN_WORKER"


@dataclass
class WorkerCapabilities:
    vm: bool = True
    jit: bool = False
    engine: bool = True
    bytecode_cache: bool = False
    prefix_cache: bool = False


@dataclass
class WorkerRecord:
    worker_id: str
    schema_bundle: dict[str, str]
    capabilities: WorkerCapabilities
    cache_summary: dict[str, Any] = field(default_factory=dict)
    last_seen_mono: float = 0.0
    registered: bool = False


@dataclass
class ClusterRegistry:
    """Coordinator-side view of cluster workers (TCP / local)."""

    workers: dict[str, WorkerRecord] = field(default_factory=dict)
    host_schema_bundle: dict[str, str] = field(default_factory=lambda: work_unit_host_bundle())

    def set_host_bundle(self, bundle: dict[str, str]) -> None:
        self.host_schema_bundle = dict(bundle)

    def negotiate_schema(self, worker_bundle: dict[str, str]) -> tuple[str, str]:
        """
        Returns ``(RegistrationCode.*, detail)``.
        Worker must be able to **consume** tasks the coordinator emits: for each key,
        ``can_read_version(reader=worker, writer=host)`` where *host* is the coordinator
        bundle for outbound work units.
        """

        keys = (
            "register_schema_version",
            "state_schema_version",
            "bytecode_schema_version",
            "work_unit_schema_version",
        )
        code_map = {
            "register_schema_version": RegistrationCode.INCOMPATIBLE_REGISTER_SCHEMA,
            "state_schema_version": RegistrationCode.INCOMPATIBLE_STATE_SCHEMA,
            "bytecode_schema_version": RegistrationCode.INCOMPATIBLE_BYTECODE_SCHEMA,
            "work_unit_schema_version": RegistrationCode.INCOMPATIBLE_WORK_UNIT_SCHEMA,
        }
        for k in keys:
            h = str(self.host_schema_bundle.get(k, "0"))
            w = str(worker_bundle.get(k, "0"))
            if h == "0":
                continue
            if not can_read_version(reader=w, writer=h):
                return code_map[k], f"{k} coordinator={h!r} worker={w!r}"
        return RegistrationCode.OK, ""

    def register_worker(
        self,
        worker_id: str,
        *,
        schema_bundle: dict[str, str],
        capabilities: WorkerCapabilities,
        cache_summary: dict[str, Any] | None = None,
    ) -> tuple[str, str]:
        code, detail = self.negotiate_schema(schema_bundle)
        rec = WorkerRecord(
            worker_id=worker_id,
            schema_bundle=dict(schema_bundle),
            capabilities=capabilities,
            cache_summary=dict(cache_summary or {}),
            last_seen_mono=time.monotonic(),
            registered=(code == RegistrationCode.OK),
        )
        self.workers[worker_id] = rec
        return code, detail

    def heartbeat(self, worker_id: str) -> None:
        w = self.workers.get(worker_id)
        if w is not None:
            w.last_seen_mono = time.monotonic()

    def expire_stale(self, lease_sec: float, now: float | None = None) -> list[str]:
        t = now if now is not None else time.monotonic()
        out: list[str] = []
        for wid, rec in list(self.workers.items()):
            if not rec.registered:
                continue
            if t - rec.last_seen_mono > lease_sec:
                out.append(wid)
        return sorted(out)
