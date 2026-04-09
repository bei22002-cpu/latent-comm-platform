from __future__ import annotations

import struct
from typing import BinaryIO

# Deterministic length-prefixed framing: big-endian u32 length + payload (no JSON on wire as outer layer).
_FRAME_VERSION = 1


def frame_pack(payload: bytes) -> bytes:
    if len(payload) > 0xFFF_FFFF:
        raise ValueError("payload too large for frame")
    return struct.pack("!I", len(payload)) + payload


def recv_exact(sock: BinaryIO, n: int) -> bytes | None:
    """Blocking read of exactly ``n`` bytes; ``None`` on EOF before complete."""

    buf = bytearray()
    while len(buf) < n:
        chunk = sock.recv(n - len(buf))
        if not chunk:
            return None
        buf.extend(chunk)
    return bytes(buf)


def frame_read_stream(sock: BinaryIO) -> bytes | None:
    """Read one framed payload. ``None`` on clean EOF or truncated frame."""

    hdr = recv_exact(sock, 4)
    if hdr is None:
        return None
    if len(hdr) < 4:
        return None
    (ln,) = struct.unpack("!I", hdr)
    if ln > 0xFFF_FFFF:
        return None
    return recv_exact(sock, ln)
