from __future__ import annotations

import socket
import threading
import time

from latent_comm_platform.distributed.binary_protocol import MessageType, decode_message, encode_message
from latent_comm_platform.distributed.network_frame import frame_pack
from latent_comm_platform.distributed.transport import LocalQueueTransport


def _free_port() -> int:
    s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
    s.bind(("127.0.0.1", 0))
    p = s.getsockname()[1]
    s.close()
    return int(p)


def test_local_queue_and_tcp_decode_same_binary_message() -> None:
    # LocalQueueTransport path: the transport decodes message bytes identically.
    lt = LocalQueueTransport(["w0"])
    msg = encode_message(MessageType.TASK_HEARTBEAT, {"worker_id": "w0", "correlation_id": "hb"})
    lt.result_queue.put(("w0", msg))
    got = lt.receive_message(timeout=0.2)
    assert got is not None
    wid, mt, payload = got
    assert wid == "w0"
    assert mt == MessageType.TASK_HEARTBEAT
    assert payload["worker_id"] == "w0"

    # TCP path: emulate a worker that immediately sends a framed binary message after accept.
    host = "127.0.0.1"
    port = _free_port()

    def server() -> None:
        s = socket.socket(socket.AF_INET, socket.SOCK_STREAM)
        s.setsockopt(socket.SOL_SOCKET, socket.SO_REUSEADDR, 1)
        s.bind((host, port))
        s.listen(1)
        conn, _ = s.accept()
        try:
            conn.sendall(frame_pack(msg))
            time.sleep(0.05)
        finally:
            conn.close()
            s.close()

    th = threading.Thread(target=server, daemon=True)
    th.start()
    time.sleep(0.05)
    c = socket.create_connection((host, port), timeout=3.0)
    raw = c.recv(4096)
    c.close()
    assert raw
    # Strip frame header (u32 length) then decode binary protocol.
    ln = int.from_bytes(raw[:4], "big")
    payload_bytes = raw[4 : 4 + ln]
    mt2, p2, _ = decode_message(payload_bytes)
    assert mt2 == MessageType.TASK_HEARTBEAT
    assert p2 == {"worker_id": "w0", "correlation_id": "hb"}

