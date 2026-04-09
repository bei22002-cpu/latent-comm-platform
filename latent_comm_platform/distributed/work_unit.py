from __future__ import annotations

import base64
import hashlib
import json
from dataclasses import dataclass, field
from typing import Any, Literal

from ..schema_versions import (
    REGISTER_SCHEMA_VERSION,
    STATE_SCHEMA_VERSION,
    BYTECODE_SCHEMA_VERSION,
    WORK_UNIT_SCHEMA_VERSION,
    can_read_version,
)

ExecutionMode = Literal["vm", "jit", "engine"]

# Phase 8 explicit versions (opt-in when fields non-"0")
CURRENT_WORK_UNIT_BUNDLE = {
    "register_schema_version": REGISTER_SCHEMA_VERSION,
    "state_schema_version": STATE_SCHEMA_VERSION,
    "bytecode_schema_version": BYTECODE_SCHEMA_VERSION,
    "work_unit_schema_version": WORK_UNIT_SCHEMA_VERSION,
}


class WorkUnitSchemaError(ValueError):
    """Deterministic incompatibility signal for workers/coordinators."""

    def __init__(self, code: str, detail: str) -> None:
        super().__init__(f"{code}: {detail}")
        self.code = code
        self.detail = detail


def host_contract_from_settings(settings: Any) -> dict[str, str]:
    """Runtime host capability for distributed workers (opt-in typed contract)."""

    if getattr(settings, "work_unit_typed_contract_host", False):
        return dict(CURRENT_WORK_UNIT_BUNDLE)
    return dict.fromkeys(CURRENT_WORK_UNIT_BUNDLE, "0")


def check_work_unit_compatibility(host: dict[str, str], wu: WorkUnit) -> None:
    """
    Raises :class:`WorkUnitSchemaError` when the work unit declares schema versions
    the host cannot consume. Legacy units use ``\"0\"`` for typed slots (unrestricted).
    """

    pairs = [
        ("register_schema_version", wu.register_schema_version),
        ("state_schema_version", wu.state_schema_version),
        ("bytecode_schema_version", wu.bytecode_schema_version),
        ("work_unit_schema_version", wu.work_unit_schema_version),
    ]
    for key, wver in pairs:
        hver = str(host.get(key, "0"))
        if wver == "0":
            continue
        if not can_read_version(reader=hver, writer=wver):
            raise WorkUnitSchemaError("SCHEMA_INCOMPATIBLE", f"{key} host={hver!r} unit={wver!r}")


@dataclass(frozen=True)
class WorkUnit:
    """
    Immutable work parcel for distributed execution.
    Identical fields serialize to identical fingerprints.
    """

    task_id: str
    node_id: str
    bytecode_sha256: str
    bytecode: bytes
    schema_version: str
    context_signature: str | None
    execution_mode: ExecutionMode
    sandbox: dict[str, Any]  # max_instructions, timeout_sec, max_memory_estimate
    retry_count: int
    parent: dict[str, Any] = field(default_factory=dict)  # join_id, plan_fp, mode, confidence
    correlation_id: str = ""
    register_schema_version: str = "0"
    state_schema_version: str = "0"
    bytecode_schema_version: str = "0"
    work_unit_schema_version: str = "0"

    def __post_init__(self) -> None:
        if not self.correlation_id:
            object.__setattr__(self, "correlation_id", self.fingerprint())

    def to_canonical_dict(self) -> dict[str, Any]:
        d = {
            "task_id": self.task_id,
            "node_id": self.node_id,
            "bytecode_sha256": self.bytecode_sha256,
            "bytecode_b64": base64.b64encode(self.bytecode).decode("ascii"),
            "schema_version": self.schema_version,
            "context_signature": self.context_signature,
            "execution_mode": self.execution_mode,
            "sandbox": dict(sorted(self.sandbox.items(), key=lambda x: str(x[0]))),
            "retry_count": int(self.retry_count),
            "parent": json.loads(
                json.dumps(self.parent, sort_keys=True, separators=(",", ":"))
            ),
            "correlation_id": self.correlation_id,
            "register_schema_version": self.register_schema_version,
            "state_schema_version": self.state_schema_version,
            "bytecode_schema_version": self.bytecode_schema_version,
            "work_unit_schema_version": self.work_unit_schema_version,
        }
        return d

    def fingerprint(self) -> str:
        """Stable hash excluding correlation_id so auto-id does not recurse."""

        base = {
            "task_id": self.task_id,
            "node_id": self.node_id,
            "bytecode_sha256": self.bytecode_sha256,
            "bytecode_b64": base64.b64encode(self.bytecode).decode("ascii"),
            "schema_version": self.schema_version,
            "context_signature": self.context_signature,
            "execution_mode": self.execution_mode,
            "sandbox": dict(sorted(self.sandbox.items(), key=lambda x: str(x[0]))),
            "retry_count": int(self.retry_count),
            "parent": json.loads(
                json.dumps(self.parent, sort_keys=True, separators=(",", ":"))
            ),
            "register_schema_version": self.register_schema_version,
            "state_schema_version": self.state_schema_version,
            "bytecode_schema_version": self.bytecode_schema_version,
            "work_unit_schema_version": self.work_unit_schema_version,
        }
        raw = json.dumps(base, sort_keys=True, separators=(",", ":")).encode("utf-8")
        return hashlib.sha256(raw).hexdigest()

    def to_bytes(self) -> bytes:
        return json.dumps(self.to_canonical_dict(), sort_keys=True, separators=(",", ":")).encode("utf-8")

    @staticmethod
    def from_bytes(data: bytes) -> WorkUnit:
        d = json.loads(data.decode("utf-8"))
        bc = base64.b64decode(d["bytecode_b64"])
        return WorkUnit(
            task_id=str(d["task_id"]),
            node_id=str(d["node_id"]),
            bytecode_sha256=str(d["bytecode_sha256"]),
            bytecode=bc,
            schema_version=str(d["schema_version"]),
            context_signature=d.get("context_signature"),
            execution_mode=str(d["execution_mode"]),  # type: ignore[arg-type]
            sandbox=dict(d.get("sandbox", {})),
            retry_count=int(d.get("retry_count", 0)),
            parent=dict(d.get("parent", {})),
            correlation_id=str(d.get("correlation_id", "")),
            register_schema_version=str(d.get("register_schema_version", "0")),
            state_schema_version=str(d.get("state_schema_version", "0")),
            bytecode_schema_version=str(d.get("bytecode_schema_version", "0")),
            work_unit_schema_version=str(d.get("work_unit_schema_version", "0")),
        )

    def to_transport_payload(self) -> dict[str, Any]:
        """
        Phase 11 transport payload (typed dict). This is the canonical structure for binary protocol.
        """

        return {
            "task_id": self.task_id,
            "node_id": self.node_id,
            "bytecode_sha256": self.bytecode_sha256,
            "bytecode": self.bytecode,
            "schema_version": self.schema_version,
            "context_signature": self.context_signature or "",
            "execution_mode": self.execution_mode,
            "sandbox": dict(sorted(self.sandbox.items(), key=lambda x: str(x[0]))),
            "retry_count": int(self.retry_count),
            "parent": dict(self.parent),
            "correlation_id": self.correlation_id,
            "register_schema_version": self.register_schema_version,
            "state_schema_version": self.state_schema_version,
            "bytecode_schema_version": self.bytecode_schema_version,
            "work_unit_schema_version": self.work_unit_schema_version,
        }


def encode_work_unit_binary(wu: WorkUnit) -> bytes:
    from ..crp_types import encode_typed_value_transport

    return encode_typed_value_transport(wu.to_transport_payload())


def decode_work_unit_binary(data: bytes) -> WorkUnit:
    from ..crp_types import decode_typed_value_transport, TypedValueError

    try:
        v, i = decode_typed_value_transport(data, 0)
    except TypedValueError as e:
        raise ValueError(str(e)) from e
    if i != len(data):
        raise ValueError("trailing garbage")
    if not isinstance(v, dict):
        raise ValueError("work unit payload must be dict")
    d = dict(v)
    return WorkUnit(
        task_id=str(d.get("task_id", "")),
        node_id=str(d.get("node_id", "")),
        bytecode_sha256=str(d.get("bytecode_sha256", "")),
        bytecode=bytes(d.get("bytecode", b"") or b""),
        schema_version=str(d.get("schema_version", "")),
        context_signature=(str(d.get("context_signature", "")) or None),
        execution_mode=str(d.get("execution_mode", "vm")),  # type: ignore[arg-type]
        sandbox=dict(d.get("sandbox") or {}),
        retry_count=int(d.get("retry_count", 0) or 0),
        parent=dict(d.get("parent") or {}),
        correlation_id=str(d.get("correlation_id", "")),
        register_schema_version=str(d.get("register_schema_version", "0")),
        state_schema_version=str(d.get("state_schema_version", "0")),
        bytecode_schema_version=str(d.get("bytecode_schema_version", "0")),
        work_unit_schema_version=str(d.get("work_unit_schema_version", "0")),
    )


def work_unit_payload_compact_typed(wu: WorkUnit) -> bytes:
    """Smaller on-wire blob: typed nested dict via :func:`crp_types.encode_typed_value`."""

    from ..crp_types import encode_typed_value

    payload = {
        "task_id": wu.task_id,
        "node_id": wu.node_id,
        "bc_sha": wu.bytecode_sha256,
        "bc": wu.bytecode,
        "sv": wu.schema_version,
        "ctx": wu.context_signature or "",
        "mode": wu.execution_mode,
        "sb": dict(sorted(wu.sandbox.items(), key=lambda x: str(x[0]))),
        "retry": wu.retry_count,
        "par": wu.parent,
        "cid": wu.correlation_id,
        "rsv": wu.register_schema_version,
        "ssv": wu.state_schema_version,
        "bsv": wu.bytecode_schema_version,
        "wusv": wu.work_unit_schema_version,
    }
    return encode_typed_value(payload)
