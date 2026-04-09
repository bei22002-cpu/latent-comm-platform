from __future__ import annotations

import time
import hashlib
from dataclasses import dataclass, field
from typing import Any, Callable

from .cache_directory import CacheDirectory
from .cluster_registry import ClusterRegistry
from .membership import MembershipState
from .binary_protocol import MessageType, decode_message as decode_message_bin
from .protocol import CACHE_SUMMARY_PUBLISH, TASK_FAIL, TASK_HEARTBEAT, TASK_RESULT
from .state_diff_binary import decode_state_diff_binary
from .transport import LocalQueueTransport, Transport
from .work_unit import WorkUnit
from ..capabilities import CapabilityKind, build_capability
from ..policy import PolicyDecision, PolicyEngine


@dataclass
class DistributedMetrics:
    work_units_dispatched: int = 0
    work_unit_retries: int = 0
    remote_cache_hits: int = 0
    placement_preferred: int = 0
    warm_cache_reuse: int = 0
    worker_throughput: dict[str, int] = field(default_factory=dict)
    cache_hits_by_worker: dict[str, int] = field(default_factory=dict)
    latencies_ms: list[float] = field(default_factory=list)
    cache_summary_updates: int = 0
    routed_to_full_cache: int = 0
    routed_to_prefix_cache: int = 0
    routed_to_jit_warm: int = 0
    routing_fallbacks: int = 0

    def snapshot(self, settings: Any) -> dict[str, Any]:
        lat = self.latencies_ms
        avg = sum(lat) / len(lat) if lat else 0.0
        thr = sorted(self.worker_throughput.items(), key=lambda x: x[0])
        ch = sorted(self.cache_hits_by_worker.items(), key=lambda x: x[0])
        return {
            "distributed_enabled": bool(getattr(settings, "distributed_enable", False)),
            "workers_active": int(getattr(settings, "distributed_workers", 0)),
            "work_units_dispatched": self.work_units_dispatched,
            "work_unit_retries": self.work_unit_retries,
            "remote_cache_hits": self.remote_cache_hits,
            "placement_stats": {
                "preferred_placements": self.placement_preferred,
                "warm_cache_reuse": self.warm_cache_reuse,
                "avg_latency_ms": round(avg, 4),
                "worker_throughput": {k: v for k, v in thr},
                "cache_hits_by_worker": {k: v for k, v in ch},
            },
            "cluster_routing": {
                "cache_summary_updates": int(self.cache_summary_updates),
                "routed_to_full_cache": int(self.routed_to_full_cache),
                "routed_to_prefix_cache": int(self.routed_to_prefix_cache),
                "routed_to_jit_warm": int(self.routed_to_jit_warm),
                "routing_fallbacks": int(self.routing_fallbacks),
            },
        }


def _failure_payload(u: WorkUnit, *, err: str, detail: str, marker: str) -> dict[str, Any]:
    return {
        "node_id": u.node_id,
        "correlation_id": u.correlation_id,
        "failure": True,
        "error": err,
        "detail": detail,
        "fragment": {"branch": u.node_id, "status": "failed", "marker": marker},
        "state_diff": {
            "added": {marker: {u.node_id: {"error": err, "detail": detail}}},
            "updated": {},
            "removed": [],
        },
        "outcome": {"status": "worker_failed"},
        "out_atoms": [],
        "metrics": {},
        "trace_summary": {},
        "worker_id": "",
        "replay_identity_hash": "",
    }


@dataclass
class DistributedCoordinator:
    """
    Dispatches :class:`WorkUnit` via :class:`Transport`, collects results with leases/retries.
    """

    transport: Transport
    settings: Any
    cache_directory: CacheDirectory | None = None
    cluster_registry: ClusterRegistry | None = None
    membership: MembershipState | None = None
    metrics: DistributedMetrics = field(default_factory=DistributedMetrics)
    _dispatch_mono: dict[str, float] = field(default_factory=dict)
    _lease_deadline: dict[str, float] = field(default_factory=dict)
    _warm_dispatch: dict[str, bool] = field(default_factory=dict)
    # Phase 12: idempotent assignment/result handling (opt-in via settings)
    _sent_assignments: set[str] = field(default_factory=set)
    _seen_results: set[str] = field(default_factory=set)
    policy_engine: PolicyEngine | None = None

    def _candidate_workers(self) -> list[str]:
        ids = list(self.transport.worker_ids)
        if self.membership is None:
            return sorted(ids)
        active = self.membership.active_worker_ids()
        # If membership is present but empty (e.g. local mode), fall back to transport ids.
        return active if active else sorted(ids)

    def route_work_unit(self, wu: WorkUnit) -> str:
        ids = self._candidate_workers()
        if not ids:
            raise RuntimeError("no workers")
        pref: str | None = None
        if self.cache_directory is not None and getattr(
            self.settings, "distributed_route_warm_cache", False
        ):
            if self.cache_directory.worker_bytecode_sets:
                pref = self.cache_directory.preferred_worker_rich(
                    wu.bytecode_sha256,
                    prefix_key=str(wu.parent.get("plan_fp", ""))[:16] or None,
                    worker_candidates=ids,
                )
            if pref is None:
                pref = self.cache_directory.preferred_worker(wu.bytecode_sha256)
            if pref is not None and pref in ids:
                self.metrics.placement_preferred += 1
                self._warm_dispatch[wu.correlation_id] = True
                # Routing attribution (deterministic; based on advertised sets).
                bset = self.cache_directory.worker_bytecode_sets.get(pref, frozenset())
                pset = self.cache_directory.worker_prefix_keys.get(pref, frozenset())
                jset = self.cache_directory.worker_jit_hot.get(pref, frozenset())
                if wu.bytecode_sha256 in bset:
                    self.metrics.routed_to_full_cache += 1
                elif str(wu.parent.get("plan_fp", ""))[:16] and str(wu.parent.get("plan_fp", ""))[:16] in pset:
                    self.metrics.routed_to_prefix_cache += 1
                elif wu.bytecode_sha256 in jset:
                    self.metrics.routed_to_jit_warm += 1
                return pref
        self._warm_dispatch[wu.correlation_id] = False
        try:
            base_seed = int(str(wu.correlation_id)[:16], 16)
        except Exception:
            base_seed = int(hashlib.sha256(str(wu.correlation_id).encode("utf-8")).hexdigest()[:16], 16)
        base = base_seed % len(ids)
        slot = (base + wu.retry_count) % len(ids)
        self.metrics.routing_fallbacks += 1
        return ids[slot]

    def route_batch(self, units: list[WorkUnit]) -> dict[str, str]:
        """
        Deterministic routing plan: correlation_id -> worker_id.
        """

        out: dict[str, str] = {}
        for u in sorted(units, key=lambda x: x.node_id):
            out[u.correlation_id] = self.route_work_unit(u)
        return out

    def execute_batch(
        self,
        units: list[WorkUnit],
        *,
        cache_hit_fn: Callable[[WorkUnit, str], bool] | None = None,
    ) -> list[dict[str, Any]]:
        lease = float(getattr(self.settings, "distributed_lease_sec", 30.0))
        max_retries = int(getattr(self.settings, "distributed_max_retries", 2))
        units_sorted = sorted(units, key=lambda u: u.node_id)
        pending: dict[str, WorkUnit] = {u.correlation_id: u for u in units_sorted}
        results_by_cid: dict[str, dict[str, Any]] = {}
        fail_counts: dict[str, int] = {u.correlation_id: 0 for u in units_sorted}

        def dispatch(u: WorkUnit) -> None:
            wid = self.route_work_unit(u)
            if getattr(self.settings, "policy_enable", False):
                pol = self.policy_engine or PolicyEngine(self.settings)
                self.policy_engine = pol
                subject = {
                    "task_id": str(u.parent.get("task_id", "")) if isinstance(u.parent, dict) else "",
                    "branch_id": str(u.node_id),
                    "receiver": "distributed_coordinator",
                    "runtime_mode": "task",
                    "distributed_mode": str(getattr(self.settings, "distributed_mode", "")),
                    "replay_mode": str(getattr(self.settings, "effect_replay_mode", "")),
                }
                cap = build_capability(kind=CapabilityKind.DISTRIBUTED_DISPATCH, target=str(wid), scope=subject)
                d, _meta = pol.evaluate_capability(cap, subject=subject)
                if d != PolicyDecision.ALLOW:
                    # Deterministic: refuse dispatch (caller will time out → retry path is deterministic).
                    return
            # Deterministic assignment id: work-unit fingerprint + leader epoch + retry_count
            epoch = int(getattr(self.settings, "distributed_leader_epoch", 0))
            assignment_id = hashlib.sha256(
                f"{u.correlation_id}|{epoch}|{u.retry_count}".encode("utf-8")
            ).hexdigest()
            if getattr(self.settings, "distributed_assignment_dedupe", True):
                if assignment_id in self._sent_assignments:
                    return
                self._sent_assignments.add(assignment_id)
            from .work_unit import encode_work_unit_binary

            self.transport.send_message(
                wid,
                MessageType.TASK_ASSIGN,
                {"correlation_id": u.correlation_id, "assignment_id": assignment_id, "work_unit_bin": encode_work_unit_binary(u)},
            )
            self.metrics.work_units_dispatched += 1
            now_d = time.monotonic()
            self._dispatch_mono[u.correlation_id] = now_d
            self._lease_deadline[u.correlation_id] = now_d + lease
            if cache_hit_fn is not None and cache_hit_fn(u, wid):
                self.metrics.cache_hits_by_worker[wid] = self.metrics.cache_hits_by_worker.get(wid, 0) + 1

        for u in units_sorted:
            dispatch(u)

        global_deadline = time.monotonic() + lease * (max_retries + 3) * max(len(units), 1) + 10.0

        while pending and time.monotonic() < global_deadline:
            got = self.transport.receive_result(timeout=0.15)
            now = time.monotonic()
            if got is not None:
                _src_wid, blob = got
                try:
                    mt, p, _flags = decode_message_bin(blob)
                except Exception:
                    mt, p = None, {}
                cid = str(p.get("correlation_id", ""))
                if mt == MessageType.CACHE_SUMMARY_PUBLISH:
                    if self.cache_directory is not None:
                        applied = self.cache_directory.merge_cache_summary(
                            str(p.get("worker_id", _src_wid)),
                            version=int(p.get("version", 0) or 0),
                            bytecode_hashes=list(p.get("bytecode_hashes") or []),
                            prefix_keys=list(p.get("prefix_keys") or []),
                            jit_hot_hashes=list(p.get("jit_hot_hashes") or []),
                            jit_verified_hashes=list(p.get("jit_verified_hashes") or []),
                            jit_plan_fps=dict(p.get("jit_plan_fps") or {}),
                        )
                        if applied:
                            self.metrics.cache_summary_updates += 1
                    continue
                if mt == MessageType.TASK_HEARTBEAT:
                    hb_wid = str(p.get("worker_id", _src_wid))
                    if self.cluster_registry is not None:
                        self.cluster_registry.heartbeat(hb_wid)
                    if self.membership is not None:
                        self.membership.heartbeat(hb_wid)
                    continue
                if mt == MessageType.TASK_RESULT:
                    t0 = self._dispatch_mono.pop(cid, now)
                    self._lease_deadline.pop(cid, None)
                    self.metrics.latencies_ms.append((now - t0) * 1000.0)
                    self.metrics.worker_throughput[_src_wid] = (
                        self.metrics.worker_throughput.get(_src_wid, 0) + 1
                    )
                    local_hit = bool((p.get("metrics") or {}).get("local_cache_hit"))
                    if local_hit:
                        self.metrics.cache_hits_by_worker[_src_wid] = (
                            self.metrics.cache_hits_by_worker.get(_src_wid, 0) + 1
                        )
                    if self._warm_dispatch.get(cid):
                        self.metrics.warm_cache_reuse += 1
                        self.metrics.remote_cache_hits += 1
                    if cid in pending:
                        bc = pending[cid].bytecode_sha256
                        if self.cache_directory is not None:
                            self.cache_directory.record_execution(bc, _src_wid, cache_hit=local_hit)
                        # Decode state diff if provided in binary.
                        if "state_diff_bin" in p and "state_diff" not in p:
                            try:
                                sd = decode_state_diff_binary(bytes(p.get("state_diff_bin") or b""))
                                p["state_diff"] = sd.model_dump()
                            except Exception:
                                p["state_diff"] = {}
                        results_by_cid[cid] = p
                        pending.pop(cid, None)
                    if self.membership is not None:
                        self.membership.complete(_src_wid, cid)
                    # Result idempotency
                    aid = str(p.get("assignment_id", ""))
                    if getattr(self.settings, "distributed_assignment_dedupe", True) and aid:
                        if aid in self._seen_results:
                            continue
                        self._seen_results.add(aid)
                elif mt == MessageType.TASK_FAIL:
                    u = pending.get(cid)
                    if u is None:
                        continue
                    if self.membership is not None:
                        self.membership.record_failure(_src_wid)
                    fail_counts[cid] = fail_counts.get(cid, 0) + 1
                    if fail_counts[cid] <= max_retries:
                        self.metrics.work_unit_retries += 1
                        new_u = WorkUnit(
                            task_id=u.task_id,
                            node_id=u.node_id,
                            bytecode_sha256=u.bytecode_sha256,
                            bytecode=u.bytecode,
                            schema_version=u.schema_version,
                            context_signature=u.context_signature,
                            execution_mode=u.execution_mode,
                            sandbox=dict(u.sandbox),
                            retry_count=u.retry_count + 1,
                            parent=dict(u.parent),
                            correlation_id=u.correlation_id,
                            register_schema_version=u.register_schema_version,
                            state_schema_version=u.state_schema_version,
                            bytecode_schema_version=u.bytecode_schema_version,
                            work_unit_schema_version=u.work_unit_schema_version,
                        )
                        pending[cid] = new_u
                        dispatch(new_u)
                    else:
                        results_by_cid[cid] = _failure_payload(
                            u, err=str(p.get("error", "TASK_FAIL")), detail=str(p.get("detail", "")), marker="dist_fail"
                        )
                        self._lease_deadline.pop(cid, None)
                        self._dispatch_mono.pop(cid, None)
                        pending.pop(cid, None)
                    if self.membership is not None:
                        self.membership.complete(_src_wid, cid)

            for cid in list(pending.keys()):
                u = pending[cid]
                if now < self._lease_deadline.get(cid, 0):
                    continue
                fail_counts[cid] = fail_counts.get(cid, 0) + 1
                if fail_counts[cid] <= max_retries:
                    self.metrics.work_unit_retries += 1
                    new_u = WorkUnit(
                        task_id=u.task_id,
                        node_id=u.node_id,
                        bytecode_sha256=u.bytecode_sha256,
                        bytecode=u.bytecode,
                        schema_version=u.schema_version,
                        context_signature=u.context_signature,
                        execution_mode=u.execution_mode,
                        sandbox=dict(u.sandbox),
                        retry_count=u.retry_count + 1,
                        parent=dict(u.parent),
                        correlation_id=u.correlation_id,
                        register_schema_version=u.register_schema_version,
                        state_schema_version=u.state_schema_version,
                        bytecode_schema_version=u.bytecode_schema_version,
                        work_unit_schema_version=u.work_unit_schema_version,
                    )
                    pending[cid] = new_u
                    dispatch(new_u)
                else:
                    results_by_cid[cid] = _failure_payload(
                        u, err="lease_timeout", detail="ownership_expired", marker="dist_timeout"
                    )
                    self._dispatch_mono.pop(cid, None)
                    self._lease_deadline.pop(cid, None)
                    pending.pop(cid, None)

        for cid, u in list(pending.items()):
            results_by_cid[cid] = _failure_payload(
                u, err="aborted", detail="global_deadline", marker="dist_aborted"
            )
            pending.pop(cid)

        self._warm_dispatch.clear()
        ordered = sorted(results_by_cid.values(), key=lambda x: str(x.get("node_id", "")))
        return ordered

    def shutdown_workers(self) -> None:
        for wid in self.transport.worker_ids:
            self.transport.shutdown_worker(wid)


def start_local_worker_processes(
    transport: LocalQueueTransport,
    *,
    trace: bool,
) -> list[Any]:
    """Spawn one OS process per worker id; returns Process list."""

    import multiprocessing as mp

    procs: list[Any] = []
    from .worker import distributed_worker_main

    ctx: mp.context.BaseContext = transport.ctx  # type: ignore[attr-defined]
    for wid in transport.worker_ids:
        p = ctx.Process(
            target=distributed_worker_main,
            args=((wid, transport.cmd_queues[wid], transport.result_queue, trace),),
        )
        p.start()
        procs.append(p)
    return procs
