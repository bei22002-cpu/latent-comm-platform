from __future__ import annotations

import socket
import threading
import time
from dataclasses import replace

from latent_comm_platform.config import Settings
from latent_comm_platform.crp_bytecode import bytecode_sha256, compile_atoms_to_bytecode
from latent_comm_platform.distributed.cache_directory import CacheDirectory
from latent_comm_platform.distributed.cluster_registry import ClusterRegistry
from latent_comm_platform.distributed.coordinator import DistributedCoordinator, DistributedMetrics
from latent_comm_platform.distributed.membership import MembershipState
from latent_comm_platform.distributed.tcp_transport import TCPTransport, TCPWorkerServer
from latent_comm_platform.distributed.work_unit import CURRENT_WORK_UNIT_BUNDLE, WorkUnit
from latent_comm_platform.distributed.worker import execute_work_unit
from latent_comm_platform.protocol import CRPAtom, CRPOp


def _free_port() -> int:
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    s.bind(("127.0.0.1", 0))
    p = s.getsockname()[1]
    s.close()
    return int(p)


def test_worker_publishes_cache_summary_and_coordinator_merges() -> None:
    host = "127.0.0.1"
    port = _free_port()
    wid = "w0"

    bc = compile_atoms_to_bytecode([CRPAtom(op=CRPOp.OK, args={"x": "1"})])
    h = bytecode_sha256(bc)

    version_box = {"v": 1}

    def provider():
        return {
            "version": version_box["v"],
            "bytecode_hashes": [h],
            "prefix_keys": ["abcd1234"],
            "jit_hot_hashes": [h],
        }

    server = TCPWorkerServer(
        wid,
        host,
        port,
        schema_bundle=dict(CURRENT_WORK_UNIT_BUNDLE),
        heartbeat_sec=0.15,
        cache_summary_provider=provider,
    )

    def run() -> None:
        def exec_assign(p: dict[str, object]) -> dict[str, object]:
            # Keep the coordinator loop alive long enough to receive CACHE_SUMMARY_PUBLISH.
            time.sleep(0.25)
            from latent_comm_platform.distributed.work_unit import decode_work_unit_binary

            wu = decode_work_unit_binary(bytes(p.get("work_unit_bin") or b""))
            return execute_work_unit(wu, wid)

        server.serve_forever(exec_assign)

    th = threading.Thread(target=run, daemon=True)
    th.start()
    time.sleep(0.15)

    registry = ClusterRegistry()
    registry.set_host_bundle(dict(CURRENT_WORK_UNIT_BUNDLE))
    ms = MembershipState()
    cd = CacheDirectory()
    st = replace(Settings(), distributed_route_warm_cache=True, distributed_heartbeat_sec=0.15, distributed_lease_sec=2.0)
    tr = TCPTransport({wid: (host, port)}, registry=registry, membership=ms, settings=st)
    coord = DistributedCoordinator(tr, st, cache_directory=cd, metrics=DistributedMetrics(), cluster_registry=registry, membership=ms)

    wu = WorkUnit(
        task_id="t",
        node_id="n1",
        bytecode_sha256=h,
        bytecode=bc,
        schema_version="1",
        context_signature=None,
        execution_mode="vm",
        sandbox={"max_instructions": 64, "timeout_sec": 10.0, "max_memory_estimate": 2_000_000},
        retry_count=0,
        parent={"plan_fp": "abcd1234xxxx"},
    )
    out = coord.execute_batch([wu])
    assert len(out) == 1
    assert not out[0].get("failure")

    # Cache summary publish happens on heartbeat loop; ensure coordinator saw it.
    time.sleep(0.25)
    # Pump one receive cycle by calling execute_batch with empty list (no-op)
    # (execute_batch expects work; instead, just check directory was updated during run)
    assert cd.worker_cache_versions.get(wid, 0) >= 1
    assert h in cd.worker_bytecode_sets.get(wid, frozenset())
    assert h in cd.worker_jit_hot.get(wid, frozenset())

    tr.close_all()
    server.stop()

