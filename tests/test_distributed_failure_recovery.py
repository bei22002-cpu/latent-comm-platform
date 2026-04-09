from __future__ import annotations

import multiprocessing
import time
from dataclasses import replace

from latent_comm_platform.config import Settings
from latent_comm_platform.crp_bytecode import bytecode_sha256, compile_atoms_to_bytecode
from latent_comm_platform.distributed.cache_directory import CacheDirectory
from latent_comm_platform.distributed.coordinator import DistributedCoordinator, DistributedMetrics
from latent_comm_platform.distributed.coordinator import start_local_worker_processes
from latent_comm_platform.distributed.merge import merge_state_diffs_deterministic
from latent_comm_platform.distributed.transport import LocalQueueTransport
from latent_comm_platform.distributed.work_unit import WorkUnit
from latent_comm_platform.protocol import CRPAtom, CRPOp, StateDiff


def _st(**kw):
    return replace(Settings(), **kw)


def test_task_fail_then_retry_marks_failure_deterministically() -> None:
    ctx = multiprocessing.get_context("spawn")
    t = LocalQueueTransport(["w0"], ctx=ctx)
    st = _st(use_vm=True, distributed_max_retries=1, distributed_lease_sec=30.0)
    procs = start_local_worker_processes(t, trace=False)
    coord = DistributedCoordinator(t, st, cache_directory=None, metrics=DistributedMetrics())
    try:
        bc = compile_atoms_to_bytecode([CRPAtom(op=CRPOp.OK, args={})])
        h = bytecode_sha256(bc)
        wu = WorkUnit(
            task_id="f1",
            node_id="n1",
            bytecode_sha256="00" * 32,
            bytecode=bc,
            schema_version="1",
            context_signature=None,
            execution_mode="vm",
            sandbox={"max_instructions": 64, "timeout_sec": 5.0, "max_memory_estimate": 2_000_000},
            retry_count=0,
            parent={},
        )
        assert h != wu.bytecode_sha256
        out = coord.execute_batch([wu])
        assert len(out) == 1
        assert out[0].get("failure")
        assert coord.metrics.work_unit_retries >= 1
    finally:
        coord.shutdown_workers()
        for p in procs:
            p.join(timeout=5)
            if p.is_alive():
                p.terminate()


def test_partial_branch_failure_preserves_successful_merge() -> None:
    ctx = multiprocessing.get_context("spawn")
    t = LocalQueueTransport(["w0"], ctx=ctx)
    st = _st(use_vm=True, distributed_max_retries=0, distributed_lease_sec=20.0)
    procs = start_local_worker_processes(t, trace=False)
    coord = DistributedCoordinator(t, st, cache_directory=None, metrics=DistributedMetrics())
    try:
        ok_bc = compile_atoms_to_bytecode([CRPAtom(op=CRPOp.OK, args={"branch": "a"})])
        ok_h = bytecode_sha256(ok_bc)
        ok_u = WorkUnit(
            task_id="mix",
            node_id="parallel_a",
            bytecode_sha256=ok_h,
            bytecode=ok_bc,
            schema_version="1",
            context_signature="m",
            execution_mode="vm",
            sandbox={"max_instructions": 64, "timeout_sec": 10.0, "max_memory_estimate": 2_000_000},
            retry_count=0,
            parent={},
        )
        bad_bc = compile_atoms_to_bytecode([CRPAtom(op=CRPOp.OK, args={"branch": "b"})])
        bad_h = bytecode_sha256(bad_bc)
        bad_u = WorkUnit(
            task_id="mix",
            node_id="parallel_b",
            bytecode_sha256=bad_h,
            bytecode=bad_bc,
            schema_version="1",
            context_signature="m",
            execution_mode="vm",
            sandbox={"max_instructions": 0, "timeout_sec": 10.0, "max_memory_estimate": 2_000_000},
            retry_count=0,
            parent={},
        )
        raw = sorted(coord.execute_batch([ok_u, bad_u]), key=lambda r: r["node_id"])
        merged = merge_state_diffs_deterministic(
            [(str(r["node_id"]), StateDiff.model_validate(r.get("state_diff") or {})) for r in raw]
        )
        assert any(str(k).startswith("dist_parallel_a") for k in merged.added)
        failed = [r for r in raw if r.get("failure")]
        assert len(failed) == 1
        ok = [r for r in raw if not r.get("failure")]
        assert len(ok) == 1
    finally:
        coord.shutdown_workers()
        for p in procs:
            p.join(timeout=5)
            if p.is_alive():
                p.terminate()


def test_worker_process_death_triggers_retry_on_peer() -> None:
    ctx = multiprocessing.get_context("spawn")
    t = LocalQueueTransport(["w0", "w1"], ctx=ctx)
    st = _st(
        use_vm=True,
        distributed_workers=2,
        distributed_max_retries=2,
        distributed_lease_sec=0.35,
        distributed_route_warm_cache=False,
    )
    procs = start_local_worker_processes(t, trace=False)
    coord = DistributedCoordinator(t, st, cache_directory=CacheDirectory(), metrics=DistributedMetrics())
    try:
        bc = compile_atoms_to_bytecode([CRPAtom(op=CRPOp.OK, args={"kill": "retry"})])
        h = bytecode_sha256(bc)

        target_slot_0 = None
        for i in range(64):
            wu_try = WorkUnit(
                task_id=f"t{i}",
                node_id="solo",
                bytecode_sha256=h,
                bytecode=bc,
                schema_version="1",
                context_signature=None,
                execution_mode="vm",
                sandbox={"max_instructions": 64, "timeout_sec": 10.0, "max_memory_estimate": 2_000_000},
                retry_count=0,
                parent={},
            )
            if int(wu_try.correlation_id[:16], 16) % 2 == 0:
                target_slot_0 = wu_try
                break
        assert target_slot_0 is not None

        time.sleep(0.05)
        procs[0].terminate()
        procs[0].join(timeout=2)

        out = coord.execute_batch([target_slot_0])
        assert len(out) == 1
        assert not out[0].get("failure")
        assert coord.metrics.work_unit_retries >= 1
    finally:
        coord.shutdown_workers()
        for p in procs[-1:]:
            p.join(timeout=5)
            if p.is_alive():
                p.terminate()
