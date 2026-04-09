from __future__ import annotations

import socket
import threading
import time
from dataclasses import replace

from latent_comm_platform.config import Settings
from latent_comm_platform.crp_bytecode import bytecode_sha256, compile_atoms_to_bytecode
from latent_comm_platform.distributed.cluster_registry import ClusterRegistry
from latent_comm_platform.distributed.coordinator import DistributedCoordinator, DistributedMetrics
from latent_comm_platform.distributed.tcp_transport import TCPTransport, TCPWorkerServer
from latent_comm_platform.distributed.transport import LocalQueueTransport
from latent_comm_platform.distributed.coordinator import start_local_worker_processes
from latent_comm_platform.distributed.work_unit import CURRENT_WORK_UNIT_BUNDLE, WorkUnit
from latent_comm_platform.distributed.work_unit import decode_work_unit_binary
from latent_comm_platform.distributed.worker import execute_work_unit
from latent_comm_platform.protocol import CRPAtom, CRPOp


def _free_port() -> int:
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    s.bind(("127.0.0.1", 0))
    p = s.getsockname()[1]
    s.close()
    return int(p)


def _run_local() -> dict:
    import multiprocessing

    ctx = multiprocessing.get_context("spawn")
    t = LocalQueueTransport(["w0"], ctx=ctx)
    st = replace(
        Settings(),
        use_vm=True,
        distributed_lease_sec=45.0,
    )
    procs = start_local_worker_processes(t, trace=False)
    coord = DistributedCoordinator(t, st, cache_directory=None, metrics=DistributedMetrics())
    try:
        bc = compile_atoms_to_bytecode([CRPAtom(op=CRPOp.CHECK, args={"k": "same"})])
        h = bytecode_sha256(bc)
        wu = WorkUnit(
            task_id="cmp",
            node_id="n1",
            bytecode_sha256=h,
            bytecode=bc,
            schema_version="1",
            context_signature="x",
            execution_mode="vm",
            sandbox={"max_instructions": 64, "timeout_sec": 10.0, "max_memory_estimate": 2_000_000},
            retry_count=0,
            parent={},
        )
        return coord.execute_batch([wu])[0]
    finally:
        coord.shutdown_workers()
        for p in procs:
            p.join(timeout=8)
            if p.is_alive():
                p.terminate()


def test_tcp_result_matches_local_execution_hash() -> None:
    port = _free_port()
    host = "127.0.0.1"
    wid = "w0"
    registry = ClusterRegistry()
    registry.set_host_bundle(dict(CURRENT_WORK_UNIT_BUNDLE))

    server = TCPWorkerServer(
        wid,
        host,
        port,
        schema_bundle=dict(CURRENT_WORK_UNIT_BUNDLE),
        heartbeat_sec=60.0,
    )

    def run() -> None:
        server.serve_forever(
            lambda p: execute_work_unit(decode_work_unit_binary(bytes(p.get("work_unit_bin") or b"")), wid),
        )

    th = threading.Thread(target=run, daemon=True)
    th.start()
    time.sleep(0.15)

    st = replace(
        Settings(),
        use_vm=True,
        distributed_lease_sec=45.0,
        distributed_max_retries=2,
    )
    tr = TCPTransport({wid: (host, port)}, registry=registry, settings=st)
    coord = DistributedCoordinator(tr, st, cache_directory=None, metrics=DistributedMetrics(), cluster_registry=registry)

    bc = compile_atoms_to_bytecode([CRPAtom(op=CRPOp.CHECK, args={"k": "same"})])
    h = bytecode_sha256(bc)
    wu = WorkUnit(
        task_id="cmp",
        node_id="n1",
        bytecode_sha256=h,
        bytecode=bc,
        schema_version="1",
        context_signature="x",
        execution_mode="vm",
        sandbox={"max_instructions": 64, "timeout_sec": 10.0, "max_memory_estimate": 2_000_000},
        retry_count=0,
        parent={},
    )
    tcp_out = coord.execute_batch([wu])[0]
    tr.close_all()
    server.stop()

    local_out = _run_local()
    assert tcp_out.get("replay_identity_hash") == local_out.get("replay_identity_hash")
