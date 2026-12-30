# Copyright (c) 2026 John Beimfohr. All rights reserved.
from __future__ import annotations

"""
Central schema version identifiers for Phase 8 typed execution.
All versioning is string-based for deterministic serialization/replay.
"""

# CRP symbolic ISA (protocol atoms / ops vocabulary)
CRP_ISA_VERSION = "1"

# Bytecode wire format (see crp_bytecode.FORMAT_VERSION int — paired for tooling)
BYTECODE_FORMAT_INT = 1
BYTECODE_SCHEMA_VERSION = "1"

REGISTER_SCHEMA_VERSION = "1"
STATE_SCHEMA_VERSION = "1"
WORK_UNIT_SCHEMA_VERSION = "1"
CACHE_ENTRY_SCHEMA_VERSION = "1"
TYPED_VALUE_CODEC_VERSION = "1"


def _major(v: str) -> str:
    s = str(v).strip()
    if not s or s == "0":
        return "0"
    return s.split(".", 1)[0]


def can_read_version(*, reader: str, writer: str) -> bool:
    """
    Typed contracts (writer != ``0``) require a non-legacy reader.
    Legacy payloads (writer ``0``) are accepted by any host.
    """

    r, w = str(reader).strip(), str(writer).strip()
    if w == "0":
        return True
    if r == "0":
        return False
    return _major(r) == _major(w)


def migrate_or_reject(*, kind: str, reader: str, writer: str, _payload: object | None = None) -> dict | None:
    """
    Returns ``None`` if readable as-is; otherwise a migration dict
    ``{"migrated": bool, "detail": str}`` or raises on hard reject.

    Phase 8: no automatic migrations yet — reject when majors differ (non-zero).
    """

    if can_read_version(reader=reader, writer=writer):
        return None
    raise ValueError(f"{kind}: incompatible schema reader={reader!r} writer={writer!r}")


def work_unit_host_bundle(
    *,
    register_schema_version: str = REGISTER_SCHEMA_VERSION,
    state_schema_version: str = STATE_SCHEMA_VERSION,
    bytecode_schema_version: str = BYTECODE_SCHEMA_VERSION,
    work_unit_schema_version: str = WORK_UNIT_SCHEMA_VERSION,
) -> dict[str, str]:
    """Coordinator/worker compatibility tuple for :func:`distributed.work_unit.check_work_unit_compatibility`."""

    return {
        "register_schema_version": register_schema_version,
        "state_schema_version": state_schema_version,
        "bytecode_schema_version": bytecode_schema_version,
        "work_unit_schema_version": work_unit_schema_version,
    }
