from __future__ import annotations

import pytest

from latent_comm_platform.distributed.binary_protocol import HEADER_LEN, MAGIC, MessageType, decode_message, encode_message


def test_rejects_malformed_header_magic() -> None:
    b = bytearray(encode_message(MessageType.TASK_HEARTBEAT, {"x": 1}))
    b[0:4] = b"NOPE"
    with pytest.raises(ValueError, match="bad magic"):
        decode_message(bytes(b))


def test_rejects_truncated_header() -> None:
    with pytest.raises(ValueError, match="truncated header"):
        decode_message(b"\x00\x01")


def test_rejects_bad_payload_length() -> None:
    b = bytearray(encode_message(MessageType.TASK_HEARTBEAT, {"x": 1}))
    # payload_length field starts at offset 10
    b[10:14] = (0).to_bytes(4, "big")
    with pytest.raises(ValueError, match="bad payload length"):
        decode_message(bytes(b))


def test_rejects_non_dict_payload() -> None:
    b = encode_message(MessageType.TASK_HEARTBEAT, {"x": 1})
    # Build a message whose payload decodes to an int by swapping payload bytes.
    # Header kept valid.
    hdr = b[:HEADER_LEN]
    from latent_comm_platform.crp_types import encode_typed_value_transport

    body = encode_typed_value_transport(123)
    bad = hdr[:10] + len(body).to_bytes(4, "big") + body
    with pytest.raises(ValueError, match="payload must be dict"):
        decode_message(bad)

