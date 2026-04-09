from __future__ import annotations

import pytest

from latent_comm_platform.distributed.binary_protocol import MessageType, decode_message, encode_message


def test_binary_protocol_roundtrip_is_deterministic() -> None:
    payload = {"a": 1, "b": True, "c": [1, 2, 3], "d": {"x": "y"}, "e": b"\x00\x01"}
    b1 = encode_message(MessageType.TASK_HEARTBEAT, payload)
    b2 = encode_message(MessageType.TASK_HEARTBEAT, payload)
    assert b1 == b2

    mt, out, flags = decode_message(b1)
    assert mt == MessageType.TASK_HEARTBEAT
    assert flags == 0
    assert out == payload


def test_binary_protocol_rejects_unknown_type() -> None:
    bad = bytearray(encode_message(MessageType.TASK_HEARTBEAT, {"x": 1}))
    # Overwrite message_type u16 to 9999
    bad[6:8] = (9999).to_bytes(2, "big")
    with pytest.raises(ValueError, match="unknown message type"):
        decode_message(bytes(bad))

