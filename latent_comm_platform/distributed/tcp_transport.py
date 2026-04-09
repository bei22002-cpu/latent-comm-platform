from __future__ import annotations

import queue
import socket
import threading
import time
from typing import Any, Callable

from .cluster_registry import ClusterRegistry, RegistrationCode, WorkerCapabilities
from .binary_protocol import BinaryProtocolError, MessageType, decode_message as decode_message_bin, encode_message as encode_message_bin
from .membership import MembershipState
from .network_frame import frame_pack, frame_read_stream
from .transport import Transport
from .work_unit import decode_work_unit_binary
from .worker import execute_work_unit, _encode_task_result_binary  # type: ignore[attr-defined]


class TCPCoordinatorClient:
    """
    Blocking framed send/receive helper for one coordinator ↔ worker socket.
    """

    def __init__(self) -> None:
        self._sock: socket.socket | None = None

    def connect(self, host: str, port: int, timeout: float = 30.0) -> None:
        s = socket.create_connection((host, port), timeout=timeout)
        s.settimeout(None)
        self._sock = s

    def close(self) -> None:
        if self._sock is not None:
            try:
                self._sock.shutdown(socket.SHUT_RDWR)
            except OSError:
                pass
            try:
                self._sock.close()
            except OSError:
                pass
            self._sock = None

    def send_frame(self, payload: bytes) -> None:
        if self._sock is None:
            raise RuntimeError("not connected")
        data = frame_pack(payload)
        self._sock.sendall(data)

    def recv_frame(self) -> bytes | None:
        if self._sock is None:
            return None
        return frame_read_stream(self._sock)


class TCPTransport(Transport):
    """
    Coordinator-side transport: one TCP connection per worker, length-prefixed frames.
    Inner payload remains deterministic JSON from :func:`distributed.protocol.encode_message`.
    """

    def __init__(
        self,
        worker_endpoints: dict[str, tuple[str, int]],
        *,
        registry: ClusterRegistry | None = None,
        membership: MembershipState | None = None,
        settings: Any | None = None,
        trace_fn: Callable[[str, dict[str, Any]], None] | None = None,
    ):
        self.worker_endpoints = {w: (str(ep[0]), int(ep[1])) for w, ep in worker_endpoints.items()}
        self.worker_ids = sorted(self.worker_endpoints.keys())
        self._clients: dict[str, TCPCoordinatorClient] = {}
        self._locks: dict[str, threading.Lock] = {w: threading.Lock() for w in self.worker_ids}
        self._result_queue: queue.Queue[tuple[str, MessageType, dict[str, Any]]] = queue.Queue()
        self._recv_threads: dict[str, threading.Thread] = {}
        self._registry = registry
        self._membership = membership
        self._settings = settings
        self._trace_fn = trace_fn
        self._stopped = threading.Event()

    def _trace(self, event: str, payload: dict[str, Any]) -> None:
        if self._trace_fn is not None:
            self._trace_fn(event, payload)
        elif self._settings is not None and getattr(self._settings, "distributed_trace", False):
            try:
                from ..trace import trace_event

                trace_event(self._settings, event, payload)
            except Exception:
                pass

    def _ensure_handshake(self, worker_id: str) -> None:
        if worker_id in self._clients:
            return
        host, port = self.worker_endpoints[worker_id]
        cli = TCPCoordinatorClient()
        cli.connect(host, port)
        # Worker sends WORKER_HELLO first (binary protocol).
        first = cli.recv_frame()
        if first is None:
            cli.close()
            raise ConnectionError("worker closed before register")
        mt, p, _flags = decode_message_bin(first)
        if mt != MessageType.WORKER_HELLO:
            cli.close()
            raise ConnectionError(f"expected WORKER_HELLO, got {mt}")
        wid = str(p.get("worker_id", worker_id))
        schema_bundle = dict(p.get("schema_bundle") or {})
        transport_version = str(p.get("transport_version", "1"))
        if transport_version != "1":
            if self._membership is not None:
                self._membership.reject_member(wid, code="BAD_TRANSPORT_VERSION", detail=f"got {transport_version!r}")
            cli.send_frame(
                encode_message_bin(
                    MessageType.COORDINATOR_WELCOME,
                    {
                        "code": "BAD_TRANSPORT_VERSION",
                        "detail": f"transport_version={transport_version!r}",
                        "correlation_id": str(p.get("correlation_id", "")),
                    },
                )
            )
            cli.close()
            raise ConnectionError(f"registration rejected: BAD_TRANSPORT_VERSION transport_version={transport_version!r}")
        caps_raw = p.get("capabilities") or {}
        caps = WorkerCapabilities(
            vm=bool(caps_raw.get("vm", True)),
            jit=bool(caps_raw.get("jit", False)),
            engine=bool(caps_raw.get("engine", True)),
            bytecode_cache=bool(caps_raw.get("bytecode_cache", False)),
            prefix_cache=bool(caps_raw.get("prefix_cache", False)),
        )
        cache_summary = dict(p.get("cache_summary") or {})
        cache_digest = str(p.get("cache_summary_digest", ""))[:128]
        cache_version = int(p.get("cache_summary_version", 0) or 0)
        code = RegistrationCode.OK
        detail = ""
        host, port = self.worker_endpoints[worker_id]
        if self._membership is not None:
            self._membership.register_member(
                wid,
                host=host,
                port=port,
                schema_bundle=schema_bundle,
                capabilities=caps,
                cache_summary_version=cache_version,
            )
        if self._registry is not None:
            code, detail = self._registry.register_worker(
                wid,
                schema_bundle=schema_bundle,
                capabilities=caps,
                cache_summary=cache_summary,
            )
        if code != RegistrationCode.OK:
            if self._membership is not None:
                self._membership.reject_member(wid, code=code, detail=detail)
            cli.send_frame(
                encode_message_bin(
                    MessageType.COORDINATOR_WELCOME,
                    {"code": code, "detail": detail, "correlation_id": str(p.get("correlation_id", ""))},
                )
            )
            cli.close()
            raise ConnectionError(f"registration rejected: {code} {detail}")
        if self._membership is not None:
            self._membership.activate_member(wid)
        cli.send_frame(
            encode_message_bin(
                MessageType.COORDINATOR_WELCOME,
                {
                    "code": RegistrationCode.OK,
                    "worker_id": wid,
                    "correlation_id": str(p.get("correlation_id", "")),
                    "coordinator_schema_bundle": getattr(self._registry, "host_schema_bundle", {}),
                    "heartbeat_sec": float(getattr(self._settings, "distributed_heartbeat_sec", 15.0))
                    if self._settings is not None
                    else 15.0,
                    "lease_sec": float(getattr(self._settings, "distributed_lease_sec", 30.0))
                    if self._settings is not None
                    else 30.0,
                    "transport_version": "1",
                    "cache_summary_digest_seen": cache_digest,
                },
            )
        )
        self._clients[worker_id] = cli

        def recv_loop() -> None:
            while not self._stopped.is_set():
                try:
                    blob = cli.recv_frame()
                    if blob is None:
                        break
                    mt2, p2, _f2 = decode_message_bin(blob)
                    self._trace(
                        "distributed_tcp_recv",
                        {"worker_id": worker_id, "bytes": len(blob), "message_type": int(mt2)},
                    )
                    self._result_queue.put((worker_id, mt2, p2))
                except OSError:
                    break
                except Exception:
                    break

        t = threading.Thread(target=recv_loop, name=f"tcp-recv-{worker_id}", daemon=True)
        t.start()
        self._recv_threads[worker_id] = t

    def send_message(self, worker_id: str, msg_type: MessageType, payload: dict[str, Any]) -> None:
        with self._locks[worker_id]:
            self._ensure_handshake(worker_id)
            cli = self._clients[worker_id]
            cid = str(payload.get("correlation_id", ""))
            if self._membership is not None and msg_type == MessageType.TASK_ASSIGN:
                self._membership.assign(worker_id, cid)
            msg = encode_message_bin(msg_type, payload)
            self._trace(
                "binary_message_sent",
                {"worker_id": worker_id, "message_type": int(msg_type), "payload_size_bytes": len(msg) - 14, "bytes": len(msg), "correlation_id": cid},
            )
            cli.send_frame(msg)

    def receive_message(self, timeout: float | None) -> tuple[str, MessageType, dict[str, Any]] | None:
        try:
            return self._result_queue.get(timeout=timeout if timeout is not None else 1.0)
        except queue.Empty:
            return None

    def send_heartbeat(self, worker_id: str, payload: dict[str, Any]) -> None:
        with self._locks[worker_id]:
            if worker_id not in self._clients:
                return
            self._clients[worker_id].send_frame(encode_message_bin(MessageType.TASK_HEARTBEAT, payload))

    def shutdown_worker(self, worker_id: str) -> None:
        self._stopped.set()
        with self._locks[worker_id]:
            c = self._clients.pop(worker_id, None)
            if c is not None:
                c.close()

    def close_all(self) -> None:
        self._stopped.set()
        for wid in list(self._clients.keys()):
            self.shutdown_worker(wid)


class TCPWorkerServer:
    """
    Worker-side blocking server: one client (coordinator), framed messages.
    """

    def __init__(
        self,
        worker_id: str,
        host: str,
        port: int,
        *,
        schema_bundle: dict[str, str],
        capabilities: WorkerCapabilities | None = None,
        cache_summary: dict[str, Any] | None = None,
        cache_summary_provider: Callable[[], dict[str, Any]] | None = None,
        heartbeat_sec: float = 15.0,
        trace: bool = False,
    ):
        self.worker_id = worker_id
        self.host = host
        self.port = int(port)
        self.schema_bundle = dict(schema_bundle)
        self.capabilities = capabilities or WorkerCapabilities()
        self.cache_summary = dict(cache_summary or {})
        self.cache_summary_provider = cache_summary_provider
        self.heartbeat_sec = float(heartbeat_sec)
        self.trace = trace
        self._sock: socket.socket | None = None
        self._conn: socket.socket | None = None
        self._stop = threading.Event()
        self._send_lock = threading.Lock()

    def _send(self, payload: bytes) -> None:
        if self._conn is None:
            raise RuntimeError("no connection")
        with self._send_lock:
            self._conn.sendall(frame_pack(payload))

    def _recv(self) -> bytes | None:
        if self._conn is None:
            return None
        return frame_read_stream(self._conn)

    def serve_forever(
        self,
        execute_assign: Callable[[dict[str, Any]], dict[str, Any]],
    ) -> None:
        self._sock = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        self._sock.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        self._sock.bind((self.host, self.port))
        self._sock.listen(1)
        conn, _addr = self._sock.accept()
        self._conn = conn
        # Registration (worker speaks first): formal hello.
        reg = encode_message_bin(
            MessageType.WORKER_HELLO,
            {
                "worker_id": self.worker_id,
                "correlation_id": "register",
                "transport_version": "1",
                "schema_bundle": self.schema_bundle,
                "capabilities": {
                    "vm": self.capabilities.vm,
                    "jit": self.capabilities.jit,
                    "engine": self.capabilities.engine,
                    "bytecode_cache": self.capabilities.bytecode_cache,
                    "prefix_cache": self.capabilities.prefix_cache,
                },
                "cache_summary": self.cache_summary,
                "cache_summary_digest": str(self.cache_summary.get("digest", ""))[:128],
                "cache_summary_version": int(self.cache_summary.get("version", 0) or 0),
            },
        )
        self._send(reg)
        ack_blob = self._recv()
        if ack_blob is None:
            return
        mt, p, _flags = decode_message_bin(ack_blob)
        if mt != MessageType.COORDINATOR_WELCOME:
            return

        def hb_loop() -> None:
            while not self._stop.is_set():
                if self._stop.wait(timeout=self.heartbeat_sec):
                    break
                try:
                    self._send(
                        encode_message_bin(
                            MessageType.TASK_HEARTBEAT,
                            {
                                "worker_id": self.worker_id,
                                "correlation_id": "heartbeat",
                                "ts": time.monotonic(),
                            },
                        )
                    )
                    # Opportunistically publish cache summary (best-effort).
                    if self.cache_summary_provider is not None:
                        cs = dict(self.cache_summary_provider() or {})
                        self._send(
                            encode_message_bin(
                                MessageType.CACHE_SUMMARY_PUBLISH,
                                {
                                    "worker_id": self.worker_id,
                                    "correlation_id": "cache_summary",
                                    "version": int(cs.get("version", 0) or 0),
                                    "bytecode_hashes": list(cs.get("bytecode_hashes") or []),
                                    "prefix_keys": list(cs.get("prefix_keys") or []),
                                    "jit_hot_hashes": list(cs.get("jit_hot_hashes") or []),
                                    "jit_verified_hashes": list(cs.get("jit_verified_hashes") or []),
                                    "jit_plan_fps": dict(cs.get("jit_plan_fps") or {}),
                                },
                            )
                        )
                except OSError:
                    break

        hb_thread = threading.Thread(target=hb_loop, name="tcp-worker-hb", daemon=True)
        hb_thread.start()

        while not self._stop.is_set():
            blob = self._recv()
            if blob is None:
                break
            try:
                mt2, p = decode_message_bin(blob)[0:2]
            except Exception:
                continue
            if mt2 == MessageType.TASK_HEARTBEAT:
                continue
            if mt2 == MessageType.CACHE_SUMMARY_REQUEST:
                if self.cache_summary_provider is not None:
                    cs = dict(self.cache_summary_provider() or {})
                else:
                    cs = dict(self.cache_summary)
                self._send(
                    encode_message_bin(
                        MessageType.CACHE_SUMMARY_RESPONSE,
                        {
                            "worker_id": self.worker_id,
                            "correlation_id": str(p.get("correlation_id", "")),
                            "version": int(cs.get("version", 0) or 0),
                            "bytecode_hashes": list(cs.get("bytecode_hashes") or []),
                            "prefix_keys": list(cs.get("prefix_keys") or []),
                            "jit_hot_hashes": list(cs.get("jit_hot_hashes") or []),
                        },
                    )
                )
                continue
            if mt2 == MessageType.CACHE_SUMMARY_ACK:
                continue
            if mt2 != MessageType.TASK_ASSIGN:
                continue
            cid = str(p.get("correlation_id", ""))

            def run_task(payload: dict[str, Any] = p, correlation_id: str = cid) -> None:
                try:
                    out = execute_assign(payload)
                    # If execute_assign returned a legacy result dict, adapt to binary result payload.
                    if isinstance(out, dict) and "state_diff_bin" not in out:
                        out = _encode_task_result_binary(
                            {
                                **out,
                                "correlation_id": correlation_id,
                                "assignment_id": str(payload.get("assignment_id", "")),
                            }
                        )
                    self._send(encode_message_bin(MessageType.TASK_RESULT, {**dict(out), "correlation_id": correlation_id}))
                except Exception as e:
                    self._send(
                        encode_message_bin(
                            MessageType.TASK_FAIL,
                            {
                                "correlation_id": correlation_id,
                                "assignment_id": str(payload.get("assignment_id", "")),
                                "error": type(e).__name__,
                                "detail": str(e)[:200],
                            },
                        )
                    )

            threading.Thread(target=run_task, name="tcp-wu", daemon=True).start()

        self._stop.set()
        if self._conn is not None:
            try:
                self._conn.close()
            except OSError:
                pass
        if self._sock is not None:
            try:
                self._sock.close()
            except OSError:
                pass

    def stop(self) -> None:
        self._stop.set()
        if self._sock is not None:
            try:
                self._sock.close()
            except OSError:
                pass
