from __future__ import annotations

from pathlib import Path

import pytest

from latent_comm_platform.distributed.journal import (
    JournalError,
    RecordType,
    append_record,
    detect_truncation_or_corruption,
    iter_records,
)


def test_journal_append_and_iter_roundtrip(tmp_path: Path) -> None:
    p = tmp_path / "cp.journal"
    r1 = append_record(p, RecordType.MEMBER_REGISTERED, {"worker_id": "w0", "host": "h", "port": 1}, fsync=False)
    r2 = append_record(p, RecordType.MEMBER_ACTIVATED, {"worker_id": "w0"}, fsync=False)
    got = list(iter_records(p))
    assert [g.seq for g in got] == [r1.seq, r2.seq]
    assert got[0].rtype == RecordType.MEMBER_REGISTERED
    assert got[1].payload["worker_id"] == "w0"


def test_journal_detects_truncation(tmp_path: Path) -> None:
    p = tmp_path / "cp.journal"
    append_record(p, RecordType.MEMBER_REGISTERED, {"worker_id": "w0"}, fsync=False)
    b = p.read_bytes()
    p.write_bytes(b[:-3])  # truncate
    st = detect_truncation_or_corruption(p)
    assert not st["ok"]
    with pytest.raises(JournalError):
        list(iter_records(p))


def test_journal_detects_corruption_checksum(tmp_path: Path) -> None:
    p = tmp_path / "cp.journal"
    append_record(p, RecordType.MEMBER_REGISTERED, {"worker_id": "w0"}, fsync=False)
    b = bytearray(p.read_bytes())
    b[-1] ^= 0xFF
    p.write_bytes(bytes(b))
    st = detect_truncation_or_corruption(p)
    assert not st["ok"]
    with pytest.raises(JournalError, match="checksum"):
        list(iter_records(p))

