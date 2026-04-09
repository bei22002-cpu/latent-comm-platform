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
from latent_comm_platform.distributed.transport import parse_tcp_worker_endpoints
from latent_comm_platform.distributed.work_unit import decode_work_unit_binary
from latent_comm_platform.distributed.work_unit import CURRENT_WORK_UNIT_BUNDLE, WorkUnit
from latent_comm_platform.distributed.worker import execute_work_unit
from latent_comm_platform.protocol import CRPAtom, CRPOp


def test_parse_tcp_worker_endpoints() -> None:
    m = parse_tcp_worker_endpoints("w0@127.0.0.1:9000, w1@10.0.0.2:9001")
    assert m == {"w0": ("127.0.0.1", 9000), "w1": ("10.0.0.2", 9001)}
    assert parse_tcp_worker_endpoints("") == {}

    # whitespace + trailing commas (ignored empty fragments)
    assert parse_tcp_worker_endpoints(" w0@127.0.0.1:9000 , ") == {"w0": ("127.0.0.1", 9000)}


def test_parse_tcp_worker_endpoints_rejects_invalid_inputs() -> None:
    import pytest

    with pytest.raises(ValueError, match="duplicate worker_id"):
        parse_tcp_worker_endpoints("w0@127.0.0.1:9000,w0@127.0.0.1:9001")

    with pytest.raises(ValueError, match="duplicate host:port"):
        parse_tcp_worker_endpoints("w0@127.0.0.1:9000,w1@127.0.0.1:9000")

    with pytest.raises(ValueError, match="invalid TCP endpoint fragment"):
        parse_tcp_worker_endpoints("@127.0.0.1:9000")  # missing worker id

    with pytest.raises(ValueError, match="invalid TCP endpoint fragment"):
        parse_tcp_worker_endpoints("w0@127.0.0.1")  # missing port

    with pytest.raises(ValueError, match="invalid TCP endpoint fragment"):
        parse_tcp_worker_endpoints("w0@127.0.0.1:abc")  # non-integer port


def _free_port() -> int:
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    s.bind(("127.0.0.1", 0))
    p = s.getsockname()[1]
    s.close()
    return int(p)


def test_tcp_worker_server_and_coordinator_send_receive_work_unit() -> None:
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
            lambda p: execute_work_unit(
                decode_work_unit_binary(bytes(p.get("work_unit_bin") or b"")),
                wid,
            ),
        )

    th = threading.Thread(target=run, daemon=True)
    th.start()
    time.sleep(0.15)

    st = replace(
        Settings(),
        distributed_lease_sec=30.0,
        distributed_max_retries=2,
    )
    tr = TCPTransport({wid: (host, port)}, registry=registry, settings=st)
    coord = DistributedCoordinator(tr, st, cache_directory=None, metrics=DistributedMetrics(), cluster_registry=registry)

    bc = compile_atoms_to_bytecode([CRPAtom(op=CRPOp.OK, args={"tcp": "1"})])
    h = bytecode_sha256(bc)
    wu = WorkUnit(
        task_id="tcp1",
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
    out = coord.execute_batch([wu])
    assert len(out) == 1
    assert not out[0].get("failure")
    tr.close_all()
    server.stop()
