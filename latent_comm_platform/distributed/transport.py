from __future__ import annotations

import multiprocessing as mp
import re
from abc import ABC, abstractmethod
from typing import TYPE_CHECKING, Any

from .binary_protocol import MessageType, encode_message as encode_message_bin, decode_message as decode_message_bin

if TYPE_CHECKING:
    from .work_unit import WorkUnit

_TCP_ENDPOINT_RE = re.compile(r"^\s*([A-Za-z0-9_-]+)@([^:]+):(\d+)\s*$")


def parse_tcp_worker_endpoints(spec: str) -> dict[str, tuple[str, int]]:
    """
    Parse ``LCP_DISTRIBUTED_TCP_ENDPOINTS``: comma-separated ``worker_id@host:port``.
    Raises :class:`ValueError` on invalid fragments; empty string yields an empty map.
    """

    out: dict[str, tuple[str, int]] = {}
    seen_endpoints: set[tuple[str, int]] = set()
    for part in spec.split(","):
        part = part.strip()
        if not part:
            continue
        m = _TCP_ENDPOINT_RE.match(part)
        if not m:
            raise ValueError(f"invalid TCP endpoint fragment: {part!r}")
        wid, host, port_s = m.group(1), m.group(2), m.group(3)
        if wid in out:
            raise ValueError(f"duplicate worker_id in TCP endpoints: {wid!r}")
        ep = (host, int(port_s))
        if ep in seen_endpoints:
            raise ValueError(f"duplicate host:port in TCP endpoints: {host}:{int(port_s)}")
        seen_endpoints.add(ep)
        out[wid] = ep
    return out


class Transport(ABC):
    """Pluggable transport (local queues today; TCP/HTTP later)."""

    worker_ids: list[str]

    @abstractmethod
    def send_message(self, worker_id: str, msg_type: MessageType, payload: dict[str, Any]) -> None:
        """Send one binary-protocol message."""

    @abstractmethod
    def receive_message(self, timeout: float | None) -> tuple[str, MessageType, dict[str, Any]] | None:
        """(source_worker_id, msg_type, payload) or None on timeout."""

    @abstractmethod
    def send_heartbeat(self, worker_id: str, payload: dict[str, Any]) -> None:
        """Coordinator or worker heartbeat channel (optional in local mode)."""

    @abstractmethod
    def shutdown_worker(self, worker_id: str) -> None:
        """Signal worker process to exit."""

    def send_work_unit(self, worker_id: str, wu: WorkUnit, *, correlation_id: str | None = None) -> None:
        from .work_unit import WorkUnit as WU

        if not isinstance(wu, WU):
            raise TypeError("wu must be WorkUnit")
        # Phase 11: unify on binary protocol.
        from .work_unit import encode_work_unit_binary

        cid = correlation_id if correlation_id is not None else wu.correlation_id
        self.send_message(
            worker_id,
            MessageType.TASK_ASSIGN,
            {"correlation_id": cid, "work_unit_bin": encode_work_unit_binary(wu)},
        )

    def receive_result(self, timeout: float | None = None) -> tuple[str, bytes] | None:
        got = self.receive_message(timeout)
        if got is None:
            return None
        wid, mt, payload = got
        # Compatibility: return binary message bytes for existing callers that still decode old way.
        return wid, encode_message_bin(mt, payload)


class LocalQueueTransport(Transport):
    """
    Process-local multiprocessing queues (no network).
    Each worker has one command queue; one shared result queue.
    """

    def __init__(self, worker_ids: list[str], *, ctx: mp.context.BaseContext | None = None):
        self.ctx = ctx or mp.get_context("spawn")
        self.worker_ids = list(worker_ids)
        self.cmd_queues: dict[str, Any] = {w: self.ctx.Queue() for w in self.worker_ids}
        self.result_queue: Any = self.ctx.Queue()
        self._hb_queues: dict[str, Any] = {w: self.ctx.Queue() for w in self.worker_ids}

    def send_message(self, worker_id: str, msg_type: MessageType, payload: dict[str, Any]) -> None:
        self.cmd_queues[worker_id].put(encode_message_bin(msg_type, payload))

    def receive_message(self, timeout: float | None) -> tuple[str, MessageType, dict[str, Any]] | None:
        try:
            item = self.result_queue.get(timeout=timeout if timeout is not None else 1.0)
        except Exception:
            return None
        if item is None:
            return None
        wid, blob = item
        try:
            mt, payload, _flags = decode_message_bin(blob)
        except Exception:
            return None
        return str(wid), mt, payload

    def send_heartbeat(self, worker_id: str, payload: dict[str, Any]) -> None:
        # Heartbeat is a message like any other; local uses a separate queue for parity.
        self._hb_queues.get(worker_id, self.result_queue).put(
            encode_message_bin(MessageType.TASK_HEARTBEAT, payload)
        )

    def shutdown_worker(self, worker_id: str) -> None:
        self.cmd_queues[worker_id].put(None)


# TCP implementations: :class:`TCPTransport`, :class:`TCPWorkerServer`, :class:`TCPCoordinatorClient` in ``tcp_transport.py``.
