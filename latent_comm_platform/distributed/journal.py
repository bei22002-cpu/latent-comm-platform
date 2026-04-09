from __future__ import annotations

import os
import struct
import zlib
from dataclasses import dataclass
from enum import IntEnum
from pathlib import Path
from typing import Any, Iterable, Iterator

from ..crp_types import TypedValueError, decode_typed_value_transport, encode_typed_value_transport


MAGIC = b"LCPJ"
JOURNAL_VERSION = 1


class JournalError(ValueError):
    pass


class RecordType(IntEnum):
    # Stable ids: never renumber.
    MEMBER_REGISTERED = 1
    MEMBER_ACTIVATED = 2
    MEMBER_DRAINING = 3
    MEMBER_OFFLINE = 4
    MEMBER_REJECTED = 5
    CACHE_SUMMARY_MERGED = 6
    WORK_UNIT_ASSIGNED = 7
    WORK_UNIT_COMPLETED = 8
    WORK_UNIT_FAILED = 9
    WORK_UNIT_REQUEUED = 10
    SNAPSHOT_CREATED = 11


_HDR = struct.Struct("!4sHHQII")  # magic, ver(u16), type(u16), seq(u64), payload_len(u32), crc32(u32)
HDR_LEN = _HDR.size


@dataclass(frozen=True)
class JournalRecord:
    seq: int
    rtype: RecordType
    payload: dict[str, Any]
    crc32: int


def _crc32(hdr_wo_crc: bytes, payload: bytes) -> int:
    c = 0
    c = zlib.crc32(hdr_wo_crc, c)
    c = zlib.crc32(payload, c)
    return int(c) & 0xFFFFFFFF


def append_record(
    path: Path,
    rtype: RecordType,
    payload: dict[str, Any],
    *,
    seq: int | None = None,
    fsync: bool = False,
) -> JournalRecord:
    if not isinstance(rtype, RecordType):
        raise TypeError("rtype must be RecordType")
    if not isinstance(payload, dict):
        raise TypeError("payload must be dict")
    path = Path(path)
    path.parent.mkdir(parents=True, exist_ok=True)

    next_seq = int(seq) if seq is not None else (last_sequence(path) + 1)
    try:
        payload_bytes = encode_typed_value_transport(payload)
    except TypedValueError as e:
        raise JournalError(str(e)) from e

    hdr_wo_crc = struct.pack("!4sHHQI", MAGIC, int(JOURNAL_VERSION), int(rtype), int(next_seq), len(payload_bytes))
    crc = _crc32(hdr_wo_crc, payload_bytes)
    hdr = _HDR.pack(MAGIC, int(JOURNAL_VERSION), int(rtype), int(next_seq), len(payload_bytes), crc)
    blob = hdr + payload_bytes

    with open(path, "ab") as f:
        f.write(blob)
        f.flush()
        if fsync:
            os.fsync(f.fileno())

    return JournalRecord(seq=next_seq, rtype=rtype, payload=dict(payload), crc32=crc)


def iter_records(path: Path) -> Iterator[JournalRecord]:
    path = Path(path)
    if not path.is_file():
        return
        yield  # pragma: no cover
    data = path.read_bytes()
    i = 0
    while i < len(data):
        if i + HDR_LEN > len(data):
            raise JournalError("truncated header")
        magic, ver, rt, seq, ln, crc = _HDR.unpack_from(data, i)
        if magic != MAGIC:
            raise JournalError("bad magic")
        if int(ver) != int(JOURNAL_VERSION):
            raise JournalError(f"unsupported journal version {int(ver)}")
        try:
            rtype = RecordType(int(rt))
        except Exception as e:
            raise JournalError(f"unknown record type {int(rt)}") from e
        start = i + HDR_LEN
        end = start + int(ln)
        if end > len(data):
            raise JournalError("truncated payload")
        payload_bytes = data[start:end]
        hdr_wo_crc = struct.pack("!4sHHQI", MAGIC, int(JOURNAL_VERSION), int(rt), int(seq), int(ln))
        exp = _crc32(hdr_wo_crc, payload_bytes)
        if int(crc) != exp:
            raise JournalError("checksum mismatch")
        try:
            v, j = decode_typed_value_transport(payload_bytes, 0)
        except TypedValueError as e:
            raise JournalError(str(e)) from e
        if j != len(payload_bytes):
            raise JournalError("trailing garbage")
        if not isinstance(v, dict):
            raise JournalError("record payload must be dict")
        yield JournalRecord(seq=int(seq), rtype=rtype, payload=dict(v), crc32=int(crc))
        i = end


def detect_truncation_or_corruption(path: Path) -> dict[str, Any]:
    """
    Returns a deterministic status dict:
    - ok: bool
    - records_ok: int
    - error: str|None
    """

    try:
        n = 0
        for _ in iter_records(path):
            n += 1
        return {"ok": True, "records_ok": n, "error": None}
    except Exception as e:
        # Deterministic truncation/corruption signal
        return {"ok": False, "records_ok": int(locals().get("n", 0) or 0), "error": type(e).__name__ + ":" + str(e)}


def last_sequence(path: Path) -> int:
    last = 0
    try:
        for r in iter_records(path):
            last = max(last, int(r.seq))
    except Exception:
        return last
    return last


def replay_journal(records: Iterable[JournalRecord], *, apply_fn) -> Any:
    """
    Deterministically replay records by ascending sequence number.
    `apply_fn(state, record)` must be deterministic and side-effect free beyond `state`.
    """

    recs = sorted(list(records), key=lambda r: r.seq)
    state = apply_fn(None, None)  # convention: init when both None
    for r in recs:
        state = apply_fn(state, r)
    return state

