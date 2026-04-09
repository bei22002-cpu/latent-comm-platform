from __future__ import annotations

import threading
import time
import socket

import importlib

import latent_comm_platform.config as config
from latent_comm_platform.orchestrator import Orchestrator


def _bind_listen_socket(host: str, port: int) -> socket.socket:
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
    s.bind((host, port))
    s.listen(1)
    return s


def test_orchestrator_tcp_runtime_wires_through(monkeypatch) -> None:
    host = "127.0.0.1"
    # Fixed ports per hardening spec.
    s0 = _bind_listen_socket(host, 9753)
    s1 = _bind_listen_socket(host, 9754)

    monkeypatch.setenv("LCP_DISTRIBUTED_ENABLE", "1")
    monkeypatch.setenv("LCP_DISTRIBUTED_MODE", "tcp")
    monkeypatch.setenv("LCP_DISTRIBUTED_TCP_ENDPOINTS", "w0@127.0.0.1:9753,w1@127.0.0.1:9754")

    importlib.reload(config)
    st = config.Settings()
    orch = Orchestrator(st)
    coord = orch._ensure_distributed_runtime()
    assert coord is not None

    from latent_comm_platform.distributed.tcp_transport import TCPTransport

    assert isinstance(coord.transport, TCPTransport)
    assert coord.cluster_registry is not None
    assert orch._distributed_procs == []

    # Cleanup
    try:
        coord.shutdown_workers()
    finally:
        s0.close()
        s1.close()


def test_orchestrator_tcp_runtime_invalid_endpoints_returns_none(monkeypatch) -> None:
    monkeypatch.setenv("LCP_DISTRIBUTED_ENABLE", "1")
    monkeypatch.setenv("LCP_DISTRIBUTED_MODE", "tcp")
    monkeypatch.setenv("LCP_DISTRIBUTED_TCP_ENDPOINTS", "not-a-valid-endpoint")
    importlib.reload(config)
    orch = Orchestrator(config.Settings())
    assert orch._ensure_distributed_runtime() is None


def test_orchestrator_tcp_runtime_empty_endpoints_returns_none(monkeypatch) -> None:
    monkeypatch.setenv("LCP_DISTRIBUTED_ENABLE", "1")
    monkeypatch.setenv("LCP_DISTRIBUTED_MODE", "tcp")
    monkeypatch.setenv("LCP_DISTRIBUTED_TCP_ENDPOINTS", "")
    importlib.reload(config)
    orch = Orchestrator(config.Settings())
    assert orch._ensure_distributed_runtime() is None

