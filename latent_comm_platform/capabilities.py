# Copyright (c) 2026 John Beimfohr. All rights reserved.
from __future__ import annotations

import hashlib
from dataclasses import dataclass
from enum import Enum
from typing import Any

from .crp_types import encode_typed_value_transport


class CapabilityKind(str, Enum):
    MODEL_CALL = "MODEL_CALL"
    READ_EXTERNAL = "READ_EXTERNAL"
    WRITE_EXTERNAL = "WRITE_EXTERNAL"
    NETWORK_CALL = "NETWORK_CALL"
    STATEFUL_TOOL = "STATEFUL_TOOL"
    MEMORY_WRITE = "MEMORY_WRITE"
    DISTRIBUTED_DISPATCH = "DISTRIBUTED_DISPATCH"
    SPECULATION = "SPECULATION"
    REPLAN = "REPLAN"
    CACHE_MUTATION = "CACHE_MUTATION"


@dataclass(frozen=True)
class CapabilityDescriptor:
    capability_id: str
    kind: CapabilityKind
    target: str
    scope: dict[str, Any]
    constraints: dict[str, Any]
    requires_approval: bool
    risk_level: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "capability_id": self.capability_id,
            "kind": self.kind.value,
            "target": self.target,
            "scope": dict(self.scope),
            "constraints": dict(self.constraints),
            "requires_approval": bool(self.requires_approval),
            "risk_level": str(self.risk_level),
        }

    @staticmethod
    def from_dict(d: dict[str, Any]) -> "CapabilityDescriptor":
        return CapabilityDescriptor(
            capability_id=str(d.get("capability_id", "")),
            kind=CapabilityKind(str(d.get("kind", ""))),
            target=str(d.get("target", "")),
            scope=dict(d.get("scope", {}) or {}),
            constraints=dict(d.get("constraints", {}) or {}),
            requires_approval=bool(d.get("requires_approval", False)),
            risk_level=str(d.get("risk_level", "unknown")),
        )


def capability_fingerprint(
    *,
    kind: CapabilityKind,
    target: str,
    scope: dict[str, Any],
    constraints: dict[str, Any],
    requires_approval: bool,
    risk_level: str,
) -> str:
    payload = {
        "kind": kind.value,
        "target": str(target),
        "scope": {k: scope[k] for k in sorted(scope.keys())},
        "constraints": {k: constraints[k] for k in sorted(constraints.keys())},
        "requires_approval": bool(requires_approval),
        "risk_level": str(risk_level),
    }
    blob = encode_typed_value_transport(payload)
    return hashlib.sha256(blob).hexdigest()


def build_capability(
    *,
    kind: CapabilityKind,
    target: str,
    scope: dict[str, Any] | None = None,
    constraints: dict[str, Any] | None = None,
    requires_approval: bool = False,
    risk_level: str = "low",
) -> CapabilityDescriptor:
    scope_d = dict(scope or {})
    constraints_d = dict(constraints or {})
    cid = capability_fingerprint(
        kind=kind,
        target=str(target),
        scope=scope_d,
        constraints=constraints_d,
        requires_approval=requires_approval,
        risk_level=str(risk_level),
    )
    return CapabilityDescriptor(
        capability_id=cid,
        kind=kind,
        target=str(target),
        scope=scope_d,
        constraints=constraints_d,
        requires_approval=bool(requires_approval),
        risk_level=str(risk_level),
    )

