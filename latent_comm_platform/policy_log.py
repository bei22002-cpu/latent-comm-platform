# Copyright (c) 2026 John Beimfohr. All rights reserved.
from __future__ import annotations

import os
import struct
import zlib
from dataclasses import dataclass
from enum import IntEnum
from pathlib import Path
from typing import Any, Iterator

from .crp_types import TypedValueError, decode_typed_value_transport, encode_typed_value_transport


MAGIC = b"LCPP"
VERSION = 1


class PolicyLogError(ValueError):
    pass


class PolicyEventType(IntEnum):
    policy_checked = 1
    policy_allowed = 2
    policy_denied = 3
    policy_requires_approval = 4
    approval_requested = 5
    approval_denied = 6
    approval_expired = 7


_HDR = struct.Struct("!4sHHQII")  # magic, ver(u16), type(u16), seq(u64), len(u32), crc32(u32)
HDR_LEN = _HDR.size


@dataclass(frozen=True)
class PolicyEvent:
    seq: int
    etype: PolicyEventType
    payload: dict[str, Any]


def _crc32(hdr_wo_crc: bytes, payload: bytes) -> int:
    c = 0
    c = zlib.crc32(hdr_wo_crc, c)
    c = zlib.crc32(payload, c)
    return int(c) & 0xFFFFFFFF


def _last_seq(path: Path) -> int:
    last = 0
    if not path.is_file():
        return 0
    for ev in load_policy_history(path):
        last = max(last, int(ev.seq))
    return last


def append_policy_event(
    path: Path,
    etype: PolicyEventType,
    payload: dict[str, Any],
    *,
    seq: int | None = None,
    fsync: bool = False,
) -> PolicyEvent:
    if not isinstance(etype, PolicyEventType):
        raise TypeError("etype must be PolicyEventType")
    if not isinstance(payload, dict):
        raise TypeError("payload must be dict")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    next_seq = int(seq) if seq is not None else (_last_seq(path) + 1)
    try:
        body = encode_typed_value_transport(payload)
    except TypedValueError as e:
        raise PolicyLogError(str(e)) from e
    hdr_wo_crc = struct.pack("!4sHHQI", MAGIC, int(VERSION), int(etype), int(next_seq), len(body))
    crc = _crc32(hdr_wo_crc, body)
    hdr = _HDR.pack(MAGIC, int(VERSION), int(etype), int(next_seq), len(body), crc)
    blob = hdr + body
    with open(path, "ab") as f:
        f.write(blob)
        f.flush()
        if fsync:
            os.fsync(f.fileno())
    return PolicyEvent(seq=next_seq, etype=etype, payload=dict(payload))


def load_policy_history(path: Path) -> Iterator[PolicyEvent]:
    path = Path(path)
    if not path.is_file():
        return
        yield  # pragma: no cover
    data = path.read_bytes()
    i = 0
    while i < len(data):
        if i + HDR_LEN > len(data):
            raise PolicyLogError("truncated header")
        magic, ver, et, seq, ln, crc = _HDR.unpack_from(data, i)
        if magic != MAGIC:
            raise PolicyLogError("bad magic")
        if int(ver) != int(VERSION):
            raise PolicyLogError("unsupported version")
        try:
            etype = PolicyEventType(int(et))
        except Exception as e:
            raise PolicyLogError("unknown event type") from e
        start = i + HDR_LEN
        end = start + int(ln)
        if end > len(data):
            raise PolicyLogError("truncated payload")
        payload_bytes = data[start:end]
        hdr_wo_crc = struct.pack("!4sHHQI", MAGIC, int(VERSION), int(et), int(seq), int(ln))
        if int(crc) != _crc32(hdr_wo_crc, payload_bytes):
            raise PolicyLogError("checksum mismatch")
        try:
            v, j = decode_typed_value_transport(payload_bytes, 0)
        except TypedValueError as e:
            raise PolicyLogError(str(e)) from e
        if j != len(payload_bytes) or not isinstance(v, dict):
            raise PolicyLogError("bad payload")
        yield PolicyEvent(seq=int(seq), etype=etype, payload=dict(v))
        i = end


def lookup_policy_decisions(path: Path, *, capability_id: str) -> list[dict[str, Any]]:
    out: list[dict[str, Any]] = []
    cid = str(capability_id)
    for ev in load_policy_history(path):
        if str(ev.payload.get("capability_id", "")) != cid:
            continue
        out.append({"seq": ev.seq, "event": ev.etype.name, "payload": dict(ev.payload)})
    return out

