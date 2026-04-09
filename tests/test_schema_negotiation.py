from __future__ import annotations

import socket
import threading
import time

import pytest

from latent_comm_platform.distributed.cluster_registry import ClusterRegistry, RegistrationCode
from latent_comm_platform.distributed.binary_protocol import MessageType
from latent_comm_platform.distributed.tcp_transport import TCPTransport
from latent_comm_platform.distributed.work_unit import CURRENT_WORK_UNIT_BUNDLE
from latent_comm_platform.schema_versions import work_unit_host_bundle


def _free_port() -> int:
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    s.bind(("127.0.0.1", 0))
    p = s.getsockname()[1]
    s.close()
    return int(p)


def test_negotiate_rejects_worker_that_cannot_read_coordinator_schema() -> None:
    reg = ClusterRegistry()
    reg.set_host_bundle(dict(CURRENT_WORK_UNIT_BUNDLE))
    bad_worker = dict.fromkeys(CURRENT_WORK_UNIT_BUNDLE, "0")
    code, detail = reg.negotiate_schema(bad_worker)
    assert code != RegistrationCode.OK
    assert "coordinator=" in detail


def test_negotiate_accepts_matching_worker() -> None:
    reg = ClusterRegistry()
    reg.set_host_bundle(dict(work_unit_host_bundle()))
    code, detail = reg.negotiate_schema(dict(work_unit_host_bundle()))
    assert code == RegistrationCode.OK
    assert detail == ""


def test_tcp_handshake_rejects_incompatible_schema() -> None:
    port = _free_port()
    host = "127.0.0.1"
    wid = "w0"
    registry = ClusterRegistry()
    registry.set_host_bundle(dict(CURRENT_WORK_UNIT_BUNDLE))

    from latent_comm_platform.distributed.tcp_transport import TCPWorkerServer

    server = TCPWorkerServer(
        wid,
        host,
        port,
        schema_bundle=dict.fromkeys(CURRENT_WORK_UNIT_BUNDLE, "0"),
        heartbeat_sec=60.0,
    )

    def run() -> None:
        server.serve_forever(lambda p: {})

    th = threading.Thread(target=run, daemon=True)
    th.start()
    time.sleep(0.15)

    from dataclasses import replace

    from latent_comm_platform.config import Settings

    st = replace(Settings(), distributed_lease_sec=5.0)
    tr = TCPTransport({wid: (host, port)}, registry=registry, settings=st)
    with pytest.raises(ConnectionError):
        tr.send_message(wid, MessageType.TASK_HEARTBEAT, {"worker_id": wid, "correlation_id": "x"})
    tr.close_all()
    server.stop()
