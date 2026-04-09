from __future__ import annotations

import json
import multiprocessing
from dataclasses import replace

from latent_comm_platform.config import Settings
from latent_comm_platform.crp_bytecode import bytecode_sha256, compile_atoms_to_bytecode
from latent_comm_platform.distributed.coordinator import DistributedCoordinator, DistributedMetrics
from latent_comm_platform.distributed.coordinator import start_local_worker_processes
from latent_comm_platform.distributed.merge import merge_state_diffs_deterministic, result_identity_hash
from latent_comm_platform.distributed.transport import LocalQueueTransport
from latent_comm_platform.distributed.work_unit import WorkUnit
from latent_comm_platform.protocol import CRPAtom, CRPOp, StateDiff


def _settings(**kw) -> Settings:
    return replace(Settings(), **kw)


def _run_parallel_batch() -> tuple[str, str]:
    ctx = multiprocessing.get_context("spawn")
    t = LocalQueueTransport(["w0", "w1"], ctx=ctx)
    st = _settings(
        use_vm=True,
        distributed_workers=2,
        distributed_lease_sec=60.0,
        distributed_max_retries=2,
        distributed_route_warm_cache=False,
    )
    procs = start_local_worker_processes(t, trace=False)
    coord = DistributedCoordinator(t, st, cache_directory=None, metrics=DistributedMetrics())
    try:
        bc = compile_atoms_to_bytecode(
            [
                CRPAtom(op=CRPOp.ACTION, args={"v": "x1"}),
                CRPAtom(op=CRPOp.TARGET, args={"v": "y1"}),
            ]
        )
        h = bytecode_sha256(bc)
        base_kw = dict(
            bytecode_sha256=h,
            bytecode=bc,
            schema_version="1",
            context_signature="fpdag",
            execution_mode="vm",
            sandbox={"max_instructions": 128, "timeout_sec": 10.0, "max_memory_estimate": 2_000_000},
            retry_count=0,
            parent={"plan_fp": "fpdag"},
        )
        units = [
            WorkUnit(task_id="dagt", node_id="parallel_a", **base_kw),
            WorkUnit(task_id="dagt", node_id="parallel_b", **base_kw),
        ]
        raw = coord.execute_batch(units)
        items = [(str(r["node_id"]), StateDiff.model_validate(r["state_diff"])) for r in raw]
        merged = merge_state_diffs_deterministic(items)
        mo = [str(r["node_id"]) for r in sorted(raw, key=lambda x: x["node_id"])]
        ident = result_identity_hash(
            work_unit_fingerprint=units[0].correlation_id,
            worker_id="aggregate",
            bytecode_sha256=h,
            merge_order=mo,
            outcome_status="joined",
            state_diff_dump=merged.model_dump(),
        )
        h2 = result_identity_hash(
            work_unit_fingerprint=units[0].correlation_id,
            worker_id="aggregate",
            bytecode_sha256=h,
            merge_order=mo,
            outcome_status="joined",
            state_diff_dump=merged.model_dump(),
        )
        assert ident == h2
        return ident, json.dumps(merged.model_dump(), sort_keys=True, separators=(",", ":"))
    finally:
        coord.shutdown_workers()
        for p in procs:
            p.join(timeout=8)
            if p.is_alive():
                p.terminate()


def test_parallel_dag_merge_deterministic_replay_hash() -> None:
    a1, j1 = _run_parallel_batch()
    a2, j2 = _run_parallel_batch()
    assert a1 == a2
    assert j1 == j2
