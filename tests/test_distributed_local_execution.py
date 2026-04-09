from __future__ import annotations

import multiprocessing
from dataclasses import replace

from latent_comm_platform.config import Settings
from latent_comm_platform.crp_bytecode import bytecode_sha256, compile_atoms_to_bytecode
from latent_comm_platform.distributed.coordinator import DistributedCoordinator, DistributedMetrics
from latent_comm_platform.distributed.coordinator import start_local_worker_processes
from latent_comm_platform.distributed.transport import LocalQueueTransport
from latent_comm_platform.distributed.work_unit import WorkUnit
from latent_comm_platform.protocol import CRPAtom, CRPOp, StateDiff


def _pool_ctx():
    return multiprocessing.get_context("spawn")


def _make_settings(**kw) -> Settings:
    base = Settings()
    return replace(base, **kw)


def _shutdown(t: LocalQueueTransport, coord: DistributedCoordinator, procs: list) -> None:
    coord.shutdown_workers()
    for p in procs:
        p.join(timeout=8)
        if p.is_alive():
            p.terminate()
            p.join(timeout=2)


def test_local_multiprocess_execution_succeeds() -> None:
    ctx = _pool_ctx()
    t = LocalQueueTransport(["w0", "w1"], ctx=ctx)
    st = _make_settings(
        use_vm=True,
        vm_max_instructions=128,
        vm_timeout_sec=10.0,
        distributed_workers=2,
        distributed_lease_sec=45.0,
        distributed_max_retries=2,
    )
    procs = start_local_worker_processes(t, trace=False)
    coord: DistributedCoordinator | None = None
    try:
        coord = DistributedCoordinator(t, st, cache_directory=None, metrics=DistributedMetrics())
        bc = compile_atoms_to_bytecode([CRPAtom(op=CRPOp.OK, args={"t": "local"})])
        h = bytecode_sha256(bc)
        wu = WorkUnit(
            task_id="tid",
            node_id="n1",
            bytecode_sha256=h,
            bytecode=bc,
            schema_version="1",
            context_signature="ctx",
            execution_mode="vm",
            sandbox={
                "max_instructions": 128,
                "timeout_sec": 10.0,
                "max_memory_estimate": 2_000_000,
            },
            retry_count=0,
            parent={},
        )
        out = coord.execute_batch([wu])
        assert len(out) == 1
        assert not out[0].get("failure")
        sd = StateDiff.model_validate(out[0]["state_diff"])
        assert isinstance(sd, StateDiff)
    finally:
        if coord is not None:
            _shutdown(t, coord, procs)


def test_repeated_task_same_result_identity() -> None:
    ctx = _pool_ctx()
    t = LocalQueueTransport(["w0"], ctx=ctx)
    st = _make_settings(use_vm=True, distributed_lease_sec=30.0, distributed_max_retries=1)
    procs = start_local_worker_processes(t, trace=False)
    coord = DistributedCoordinator(t, st, cache_directory=None, metrics=DistributedMetrics())
    try:
        bc = compile_atoms_to_bytecode([CRPAtom(op=CRPOp.CHECK, args={"k": "a"})])
        h = bytecode_sha256(bc)
        wu = WorkUnit(
            task_id="same",
            node_id="n1",
            bytecode_sha256=h,
            bytecode=bc,
            schema_version="1",
            context_signature=None,
            execution_mode="vm",
            sandbox={"max_instructions": 64, "timeout_sec": 10.0, "max_memory_estimate": 2_000_000},
            retry_count=0,
            parent={},
        )
        a1 = coord.execute_batch([wu])[0]["replay_identity_hash"]
        a2 = coord.execute_batch([wu])[0]["replay_identity_hash"]
        assert a1 == a2
    finally:
        _shutdown(t, coord, procs)


def test_work_units_dispatched_across_workers() -> None:
    ctx = _pool_ctx()
    t = LocalQueueTransport(["w0", "w1"], ctx=ctx)
    st = _make_settings(
        use_vm=True,
        distributed_workers=2,
        distributed_route_warm_cache=False,
        distributed_lease_sec=60.0,
        distributed_max_retries=2,
    )
    procs = start_local_worker_processes(t, trace=False)
    coord = DistributedCoordinator(t, st, cache_directory=None, metrics=DistributedMetrics())
    try:
        bc = compile_atoms_to_bytecode([CRPAtom(op=CRPOp.OK, args={"m": "multi"})])
        h = bytecode_sha256(bc)
        units: list[WorkUnit] = []
        for i in range(32):
            ua = WorkUnit(
                task_id=f"T{i}",
                node_id="parallel_a",
                bytecode_sha256=h,
                bytecode=bc,
                schema_version="1",
                context_signature="x",
                execution_mode="vm",
                sandbox={"max_instructions": 64, "timeout_sec": 10.0, "max_memory_estimate": 2_000_000},
                retry_count=0,
                parent={},
            )
            ub = WorkUnit(
                task_id=f"T{i}b",
                node_id="parallel_b",
                bytecode_sha256=h,
                bytecode=bc,
                schema_version="1",
                context_signature="x",
                execution_mode="vm",
                sandbox={"max_instructions": 64, "timeout_sec": 10.0, "max_memory_estimate": 2_000_000},
                retry_count=0,
                parent={},
            )
            sa = int(ua.correlation_id[:16], 16) % 2
            sb = int(ub.correlation_id[:16], 16) % 2
            if sa != sb:
                units = [ua, ub]
                break
        assert len(units) == 2
        results = coord.execute_batch(units)
        assert len(results) == 2
        wids = {r.get("worker_id") for r in results}
        assert len(wids) >= 2
        thr = coord.metrics.worker_throughput
        assert thr.get("w0", 0) >= 1 and thr.get("w1", 0) >= 1
    finally:
        _shutdown(t, coord, procs)
