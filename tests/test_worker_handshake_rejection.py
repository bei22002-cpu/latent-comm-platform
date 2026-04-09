from __future__ import annotations

import socket
import threading
import time

import pytest

from latent_comm_platform.config import Settings
from latent_comm_platform.distributed.cluster_registry import ClusterRegistry
from latent_comm_platform.distributed.membership import MembershipState
from latent_comm_platform.distributed.binary_protocol import MessageType, encode_message
from latent_comm_platform.distributed.network_frame import frame_pack
from latent_comm_platform.distributed.tcp_transport import TCPTransport
from latent_comm_platform.distributed.work_unit import CURRENT_WORK_UNIT_BUNDLE, WorkUnit
from latent_comm_platform.crp_bytecode import compile_atoms_to_bytecode, bytecode_sha256
from latent_comm_platform.protocol import CRPAtom, CRPOp


def _free_port() -> int:
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    s.bind(("127.0.0.1", 0))
    p = s.getsockname()[1]
    s.close()
    return int(p)


def test_worker_handshake_rejects_bad_transport_version_deterministically() -> None:
    host = "127.0.0.1"
    port = _free_port()

    def server() -> None:
        s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        s.bind((host, port))
        s.listen(1)
        conn, _ = s.accept()
        # Send HELLO with bad transport version, then read coordinator reject and close.
        hello = encode_message(
            MessageType.WORKER_HELLO,
            {
                "worker_id": "w0",
                "correlation_id": "register",
                "transport_version": "999",
                "schema_bundle": dict(CURRENT_WORK_UNIT_BUNDLE),
                "capabilities": {"vm": True, "jit": False, "engine": True, "bytecode_cache": False, "prefix_cache": False},
                "cache_summary": {},
                "cache_summary_digest": "",
                "cache_summary_version": 0,
            },
        )
        conn.sendall(frame_pack(hello))
        time.sleep(0.05)
        try:
            conn.close()
        finally:
            s.close()

    th = threading.Thread(target=server, daemon=True)
    th.start()
    time.sleep(0.05)

    registry = ClusterRegistry()
    registry.set_host_bundle(dict(CURRENT_WORK_UNIT_BUNDLE))
    ms = MembershipState()
    tr = TCPTransport({"w0": (host, port)}, registry=registry, membership=ms, settings=Settings())

    bc = compile_atoms_to_bytecode([CRPAtom(op=CRPOp.OK, args={"x": "1"})])
    wu = WorkUnit(
        task_id="t",
        node_id="n1",
        bytecode_sha256=bytecode_sha256(bc),
        bytecode=bc,
        schema_version="1",
        context_signature=None,
        execution_mode="vm",
        sandbox={"max_instructions": 64, "timeout_sec": 10.0, "max_memory_estimate": 2_000_000},
        retry_count=0,
        parent={},
        correlation_id="c1",
    )

    with pytest.raises(ConnectionError, match="BAD_TRANSPORT_VERSION"):
        tr.send_work_unit("w0", wu, correlation_id=wu.correlation_id)

