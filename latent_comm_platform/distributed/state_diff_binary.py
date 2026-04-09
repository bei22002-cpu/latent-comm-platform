from __future__ import annotations

import zlib
from typing import Any

from ..crp_types import TypedValueError, decode_typed_value_transport, encode_typed_value_transport
from ..protocol import StateDiff


def encode_state_diff_binary(diff: StateDiff) -> bytes:
    payload = {
        "added": diff.added,
        "updated": diff.updated,
        "removed": list(diff.removed),
    }
    raw = encode_typed_value_transport(payload)
    comp = zlib.compress(raw, level=6)
    # Deterministic choice: only use compression when strictly smaller.
    if len(comp) + 1 < len(raw):
        return b"\x01" + comp
    return b"\x00" + raw


def decode_state_diff_binary(data: bytes) -> StateDiff:
    if not data:
        raise ValueError("empty state diff")
    mode = data[0]
    body = data[1:]
    if mode == 1:
        body = zlib.decompress(body)
    elif mode != 0:
        raise ValueError("unknown state diff encoding")
    try:
        v, i = decode_typed_value_transport(body, 0)
    except TypedValueError as e:
        raise ValueError(str(e)) from e
    if i != len(body):
        raise ValueError("trailing garbage")
    if not isinstance(v, dict):
        raise ValueError("state diff payload must be dict")
    d: dict[str, Any] = dict(v)
    return StateDiff.model_validate(
        {
            "added": d.get("added") or {},
            "updated": d.get("updated") or {},
            "removed": d.get("removed") or [],
        }
    )

