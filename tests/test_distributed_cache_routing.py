from __future__ import annotations

import multiprocessing
from dataclasses import replace

from latent_comm_platform.config import Settings
from latent_comm_platform.crp_bytecode import bytecode_sha256, compile_atoms_to_bytecode
from latent_comm_platform.distributed.cache_directory import CacheDirectory
from latent_comm_platform.distributed.coordinator import DistributedCoordinator, DistributedMetrics
from latent_comm_platform.distributed.coordinator import start_local_worker_processes
from latent_comm_platform.distributed.transport import LocalQueueTransport
from latent_comm_platform.distributed.work_unit import WorkUnit
from latent_comm_platform.protocol import CRPAtom, CRPOp


def test_repeated_work_prefers_warm_worker_when_routing_enabled() -> None:
    ctx = multiprocessing.get_context("spawn")
    t = LocalQueueTransport(["w0", "w1"], ctx=ctx)
    cd = CacheDirectory()
    st = replace(
        Settings(),
        use_vm=True,
        distributed_workers=2,
        distributed_route_warm_cache=True,
        distributed_lease_sec=45.0,
        distributed_max_retries=1,
    )
    procs = start_local_worker_processes(t, trace=False)
    coord = DistributedCoordinator(t, st, cache_directory=cd, metrics=DistributedMetrics())
    try:
        bc = compile_atoms_to_bytecode([CRPAtom(op=CRPOp.MEM_GET, args={"k": "warm"})])
        h = bytecode_sha256(bc)
        u1 = WorkUnit(
            task_id="warm",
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
        r1 = coord.execute_batch([u1])[0]
        assert not r1.get("failure")
        w_first = str(r1.get("worker_id", ""))
        assert w_first in {"w0", "w1"}
        cd.record_execution(h, w_first, cache_hit=True)

        u2 = WorkUnit(
            task_id="warm2",
            node_id="n2",
            bytecode_sha256=h,
            bytecode=bc,
            schema_version="1",
            context_signature=None,
            execution_mode="vm",
            sandbox={"max_instructions": 64, "timeout_sec": 10.0, "max_memory_estimate": 2_000_000},
            retry_count=0,
            parent={},
        )
        r2 = coord.execute_batch([u2])[0]
        assert not r2.get("failure")
        assert r2.get("worker_id") == w_first
        assert coord.metrics.placement_preferred >= 1
    finally:
        coord.shutdown_workers()
        for p in procs:
            p.join(timeout=8)
            if p.is_alive():
                p.terminate()
