from __future__ import annotations

import json
from dataclasses import asdict
from pathlib import Path
from typing import Any

from .cache_directory import CacheDirectory
from .cluster_registry import WorkerCapabilities
from .membership import ClusterMember, MembershipState


def _member_to_json(m: ClusterMember) -> dict[str, Any]:
    d = asdict(m)
    # JSON-friendly sets
    d["assigned_work_units"] = sorted(list(m.assigned_work_units))
    return d


def _member_from_json(d: dict[str, Any]) -> ClusterMember:
    # Advisory restore: never revive as active without handshake/heartbeat.
    assigned = set(str(x) for x in (d.get("assigned_work_units") or []))
    caps_raw = d.get("capabilities") or {}
    caps = WorkerCapabilities(
        vm=bool(getattr(caps_raw, "get", lambda _k, _d=None: _d)("vm", True)),
        jit=bool(getattr(caps_raw, "get", lambda _k, _d=None: _d)("jit", False)),
        engine=bool(getattr(caps_raw, "get", lambda _k, _d=None: _d)("engine", True)),
        bytecode_cache=bool(getattr(caps_raw, "get", lambda _k, _d=None: _d)("bytecode_cache", False)),
        prefix_cache=bool(getattr(caps_raw, "get", lambda _k, _d=None: _d)("prefix_cache", False)),
    )
    return ClusterMember(
        worker_id=str(d.get("worker_id", "")),
        host=str(d.get("host", "")),
        port=int(d.get("port", 0) or 0),
        schema_bundle=dict(d.get("schema_bundle") or {}),
        capabilities=caps,
        joined_at_mono=float(d.get("joined_at_mono", 0.0) or 0.0),
        last_heartbeat_mono=float(d.get("last_heartbeat_mono", 0.0) or 0.0),
        status="offline",
        failure_count=int(d.get("failure_count", 0) or 0),
        assigned_work_units=assigned,
        cache_summary_version=int(d.get("cache_summary_version", 0) or 0),
        reject_code=(str(d.get("reject_code")) if d.get("reject_code") is not None else None),
        reject_detail=(str(d.get("reject_detail")) if d.get("reject_detail") is not None else None),
    )


class ClusterSnapshot:
    """
    Advisory coordinator snapshot: useful for warm routing hints after restart.
    Never treated as truth: members restore as offline until fresh handshake/heartbeat.
    """

    def __init__(
        self,
        *,
        members: dict[str, dict[str, Any]],
        cache_directory: dict[str, Any],
        host_schema_bundle: dict[str, str] | None = None,
    ) -> None:
        self.members = members
        self.cache_directory = cache_directory
        self.host_schema_bundle = dict(host_schema_bundle or {})

    def to_json_obj(self) -> dict[str, Any]:
        return {
            "members": {k: v for k, v in sorted(self.members.items(), key=lambda x: x[0])},
            "cache_directory": dict(self.cache_directory),
            "host_schema_bundle": {k: str(v) for k, v in sorted(self.host_schema_bundle.items(), key=lambda x: x[0])},
        }

    @classmethod
    def from_state(
        cls,
        *,
        membership: MembershipState,
        cache_directory: CacheDirectory,
        host_schema_bundle: dict[str, str] | None = None,
    ) -> ClusterSnapshot:
        members = {wid: _member_to_json(m) for wid, m in sorted(membership.members.items(), key=lambda x: x[0])}
        return cls(
            members=members,
            cache_directory=cache_directory.to_json_obj(),
            host_schema_bundle=host_schema_bundle or {},
        )

    def apply(
        self,
        *,
        membership: MembershipState,
        cache_directory: CacheDirectory,
    ) -> None:
        membership.members.clear()
        for wid, md in sorted((self.members or {}).items(), key=lambda x: x[0]):
            if not isinstance(md, dict):
                continue
            m = _member_from_json(md)
            if not m.worker_id:
                continue
            membership.members[m.worker_id] = m
        cd = CacheDirectory.from_json_obj(dict(self.cache_directory or {}))
        cache_directory.bytecode_workers = cd.bytecode_workers
        cache_directory.prefix_available = cd.prefix_available
        cache_directory.worker_bytecode_sets = cd.worker_bytecode_sets
        cache_directory.worker_prefix_keys = cd.worker_prefix_keys
        cache_directory.worker_jit_hot = cd.worker_jit_hot
        cache_directory.worker_cache_versions = cd.worker_cache_versions

    def save_path(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_json_obj(), sort_keys=True), encoding="utf-8")

    @classmethod
    def load_path(cls, path: Path) -> ClusterSnapshot | None:
        if not path.is_file():
            return None
        raw = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            return None
        return cls(
            members=dict(raw.get("members") or {}),
            cache_directory=dict(raw.get("cache_directory") or {}),
            host_schema_bundle=dict(raw.get("host_schema_bundle") or {}),
        )


def create_runtime_snapshot(
    *,
    membership: MembershipState,
    cache_directory: CacheDirectory,
    leases: dict[str, dict[str, Any]],
    retry_counters: dict[str, int],
    leader_epoch: int,
    coordinator_id: str,
) -> dict[str, Any]:
    """
    Phase 12 runtime snapshot payload. Advisory-only.
    Leases are persisted but never treated as completed on restore.
    """

    snap = ClusterSnapshot.from_state(membership=membership, cache_directory=cache_directory, host_schema_bundle=None)
    return {
        **snap.to_json_obj(),
        "runtime": {
            "leader_epoch": int(leader_epoch),
            "coordinator_id": str(coordinator_id),
            "leases": {k: dict(v) for k, v in sorted(leases.items(), key=lambda x: x[0])},
            "retry_counters": {k: int(v) for k, v in sorted(retry_counters.items(), key=lambda x: x[0])},
        },
    }


def load_runtime_snapshot(path: Path) -> dict[str, Any] | None:
    if not Path(path).is_file():
        return None
    raw = json.loads(Path(path).read_text(encoding="utf-8"))
    if not isinstance(raw, dict):
        return None
    return raw


def recover_from_snapshot_and_journal(
    *,
    snapshot_obj: dict[str, Any] | None,
    journal_records: list[dict[str, Any]] | None,
    now_mono: float,
    lease_sec: float,
    max_retries: int,
) -> dict[str, Any]:
    """
    Deterministic recovery: restores advisory state and marks expired leases for requeue.
    `journal_records` is an optional list of already-decoded record dicts (rtype/payload/seq).
    """

    membership = MembershipState()
    cache_directory = CacheDirectory()
    leases: dict[str, dict[str, Any]] = {}
    retry_counters: dict[str, int] = {}
    leader_epoch = 0
    coordinator_id = ""

    if snapshot_obj:
        snap = ClusterSnapshot(
            members=dict(snapshot_obj.get("members") or {}),
            cache_directory=dict(snapshot_obj.get("cache_directory") or {}),
            host_schema_bundle=dict(snapshot_obj.get("host_schema_bundle") or {}),
        )
        snap.apply(membership=membership, cache_directory=cache_directory)
        rt = snapshot_obj.get("runtime") or {}
        if isinstance(rt, dict):
            leader_epoch = int(rt.get("leader_epoch", 0) or 0)
            coordinator_id = str(rt.get("coordinator_id", ""))
            leases = {k: dict(v) for k, v in sorted((rt.get("leases") or {}).items(), key=lambda x: str(x[0])) if isinstance(v, dict)}
            retry_counters = {k: int(v) for k, v in sorted((rt.get("retry_counters") or {}).items(), key=lambda x: str(x[0]))}

    # Apply journal deltas (minimal: leases + membership/cache records can be layered by caller in a more complete integration)
    if journal_records:
        for rec in sorted(journal_records, key=lambda r: int(r.get("seq", 0) or 0)):
            rtype = str(rec.get("rtype", ""))
            p = dict(rec.get("payload") or {})
            if rtype == "WORK_UNIT_ASSIGNED":
                aid = str(p.get("assignment_id", ""))
                if aid:
                    leases[aid] = dict(p)
            elif rtype in {"WORK_UNIT_COMPLETED", "WORK_UNIT_FAILED"}:
                aid = str(p.get("assignment_id", ""))
                if aid in leases:
                    leases.pop(aid, None)
            elif rtype == "WORK_UNIT_REQUEUED":
                aid = str(p.get("assignment_id", ""))
                retry_counters[aid] = int(p.get("retry_count", retry_counters.get(aid, 0)))

    # Deterministic lease re-evaluation on recovery.
    requeue: list[str] = []
    for aid, l in sorted(leases.items(), key=lambda x: x[0]):
        ddl = float(l.get("lease_deadline_mono", 0.0) or 0.0)
        if ddl <= float(now_mono):
            requeue.append(aid)
            # preserve retry semantics
            rc = int(l.get("retry_count", 0) or 0)
            if rc + 1 <= int(max_retries):
                l["retry_count"] = rc + 1
                l["lease_deadline_mono"] = float(now_mono) + float(lease_sec)
            else:
                l["recovery_exhausted"] = True

    return {
        "membership": membership,
        "cache_directory": cache_directory,
        "leases": leases,
        "retry_counters": retry_counters,
        "leader_epoch": leader_epoch,
        "coordinator_id": coordinator_id,
        "assignments_requeued_on_recovery": requeue,
    }

