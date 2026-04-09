from __future__ import annotations

import struct
from enum import IntEnum
from typing import Any

from ..crp_types import TypedValueError, decode_typed_value_transport, encode_typed_value_transport

MAGIC = b"LCPB"  # Latent Comm Platform Binary
PROTOCOL_VERSION: int = 1


class BinaryProtocolError(ValueError):
    pass


class MessageType(IntEnum):
    # Stable numeric ids: never renumber.
    WORKER_HELLO = 1
    COORDINATOR_WELCOME = 2
    TASK_ASSIGN = 3
    TASK_RESULT = 4
    TASK_FAIL = 5
    TASK_HEARTBEAT = 6
    CACHE_SUMMARY_PUBLISH = 7
    CACHE_SUMMARY_ACK = 8
    CACHE_SUMMARY_REQUEST = 9
    CACHE_SUMMARY_RESPONSE = 10


FLAG_DEBUG_PAYLOAD = 0x0001


_HDR_STRUCT = struct.Struct("!4sHHHI")  # magic, version(u16), type(u16), flags(u16), payload_len(u32)
HEADER_LEN = _HDR_STRUCT.size


def encode_message(msg_type: MessageType, payload: dict[str, Any], *, flags: int = 0) -> bytes:
    if not isinstance(msg_type, MessageType):
        raise TypeError("msg_type must be MessageType")
    if not isinstance(payload, dict):
        raise TypeError("payload must be dict")
    try:
        body = encode_typed_value_transport(payload)
    except TypedValueError as e:
        raise BinaryProtocolError(str(e)) from e
    hdr = _HDR_STRUCT.pack(MAGIC, int(PROTOCOL_VERSION), int(msg_type), int(flags) & 0xFFFF, len(body))
    return hdr + body


def decode_message(data: bytes) -> tuple[MessageType, dict[str, Any], int]:
    """
    Returns (msg_type, payload_dict, flags).
    Strict: validates header, type, payload length, and typed payload must decode to dict.
    """

    if not isinstance(data, (bytes, bytearray)):
        raise BinaryProtocolError("data must be bytes")
    b = bytes(data)
    if len(b) < HEADER_LEN:
        raise BinaryProtocolError("truncated header")
    magic, ver, mt, flags, ln = _HDR_STRUCT.unpack_from(b, 0)
    if magic != MAGIC:
        raise BinaryProtocolError("bad magic")
    if int(ver) != int(PROTOCOL_VERSION):
        raise BinaryProtocolError(f"unsupported protocol version {int(ver)}")
    try:
        msg_type = MessageType(int(mt))
    except Exception as e:
        raise BinaryProtocolError(f"unknown message type {int(mt)}") from e
    if ln < 0 or HEADER_LEN + ln != len(b):
        raise BinaryProtocolError("bad payload length")
    payload_bytes = b[HEADER_LEN:]
    try:
        payload, i = decode_typed_value_transport(payload_bytes, 0)
    except TypedValueError as e:
        raise BinaryProtocolError(f"payload decode error: {e}") from e
    if i != len(payload_bytes):
        raise BinaryProtocolError("trailing garbage")
    if not isinstance(payload, dict):
        raise BinaryProtocolError("payload must be dict")
    # normalize keys to str (typed dict decoding already yields str keys)
    return msg_type, dict(payload), int(flags)

