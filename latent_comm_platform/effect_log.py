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


MAGIC = b"LCPE"
VERSION = 1


class EffectLogError(ValueError):
    pass


class EffectEventType(IntEnum):
    effect_declared = 1
    effect_started = 2
    effect_succeeded = 3
    effect_failed = 4
    effect_replayed = 5
    effect_blocked = 6
    effect_committed = 7
    effect_rolled_back = 8
    model_call_declared = 101
    model_call_started = 102
    model_call_succeeded = 103
    model_call_failed = 104
    model_call_replayed = 105
    model_call_cached = 106


_HDR = struct.Struct("!4sHHQII")  # magic, ver(u16), type(u16), seq(u64), len(u32), crc32(u32)
HDR_LEN = _HDR.size


@dataclass(frozen=True)
class EffectEvent:
    seq: int
    etype: EffectEventType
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
    for ev in load_effect_history(path):
        last = max(last, int(ev.seq))
    return last


def append_effect_event(
    path: Path,
    etype: EffectEventType,
    payload: dict[str, Any],
    *,
    seq: int | None = None,
    fsync: bool = False,
) -> EffectEvent:
    if not isinstance(etype, EffectEventType):
        raise TypeError("etype must be EffectEventType")
    if not isinstance(payload, dict):
        raise TypeError("payload must be dict")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)
    next_seq = int(seq) if seq is not None else (_last_seq(path) + 1)
    try:
        body = encode_typed_value_transport(payload)
    except TypedValueError as e:
        raise EffectLogError(str(e)) from e
    hdr_wo_crc = struct.pack("!4sHHQI", MAGIC, int(VERSION), int(etype), int(next_seq), len(body))
    crc = _crc32(hdr_wo_crc, body)
    hdr = _HDR.pack(MAGIC, int(VERSION), int(etype), int(next_seq), len(body), crc)
    blob = hdr + body
    with open(path, "ab") as f:
        f.write(blob)
        f.flush()
        if fsync:
            os.fsync(f.fileno())
    return EffectEvent(seq=next_seq, etype=etype, payload=dict(payload))


def load_effect_history(path: Path) -> Iterator[EffectEvent]:
    path = Path(path)
    if not path.is_file():
        return
        yield  # pragma: no cover
    data = path.read_bytes()
    i = 0
    while i < len(data):
        if i + HDR_LEN > len(data):
            raise EffectLogError("truncated header")
        magic, ver, et, seq, ln, crc = _HDR.unpack_from(data, i)
        if magic != MAGIC:
            raise EffectLogError("bad magic")
        if int(ver) != int(VERSION):
            raise EffectLogError("unsupported version")
        try:
            etype = EffectEventType(int(et))
        except Exception as e:
            raise EffectLogError("unknown event type") from e
        start = i + HDR_LEN
        end = start + int(ln)
        if end > len(data):
            raise EffectLogError("truncated payload")
        payload_bytes = data[start:end]
        hdr_wo_crc = struct.pack("!4sHHQI", MAGIC, int(VERSION), int(et), int(seq), int(ln))
        if int(crc) != _crc32(hdr_wo_crc, payload_bytes):
            raise EffectLogError("checksum mismatch")
        try:
            v, j = decode_typed_value_transport(payload_bytes, 0)
        except TypedValueError as e:
            raise EffectLogError(str(e)) from e
        if j != len(payload_bytes) or not isinstance(v, dict):
            raise EffectLogError("bad payload")
        yield EffectEvent(seq=int(seq), etype=etype, payload=dict(v))
        i = end


def lookup_effect_by_id(path: Path, effect_id: str) -> dict[str, Any] | None:
    eid = str(effect_id)
    last: dict[str, Any] | None = None
    for ev in load_effect_history(path):
        if str(ev.payload.get("effect_id", "")) == eid:
            last = {"seq": ev.seq, "event": ev.etype.name, "payload": dict(ev.payload)}
    return last


def lookup_last_model_call_success(path: Path, effect_id: str) -> dict[str, Any] | None:
    """
    Returns the last model_call_succeeded payload for this effect_id, if present.
    Intended for deterministic replay when raw responses were captured.
    """
    eid = str(effect_id)
    last: dict[str, Any] | None = None
    for ev in load_effect_history(path):
        if ev.etype != EffectEventType.model_call_succeeded:
            continue
        if str(ev.payload.get("effect_id", "")) != eid:
            continue
        last = dict(ev.payload)
    return last

