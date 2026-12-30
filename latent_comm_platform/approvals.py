# Copyright (c) 2026 John Beimfohr. All rights reserved.
from __future__ import annotations

import hashlib
import time
from dataclasses import dataclass
from enum import Enum
from typing import Any

from .crp_types import encode_typed_value_transport


class ApprovalStatus(str, Enum):
    pending = "pending"
    approved = "approved"
    denied = "denied"
    expired = "expired"


@dataclass(frozen=True)
class ApprovalRequest:
    approval_id: str
    capability_id: str
    policy_rule_id: str
    created_at_mono: float
    expires_at_mono: float
    status: ApprovalStatus
    summary: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return {
            "approval_id": self.approval_id,
            "capability_id": self.capability_id,
            "policy_rule_id": self.policy_rule_id,
            "created_at_mono": float(self.created_at_mono),
            "expires_at_mono": float(self.expires_at_mono),
            "status": self.status.value,
            "summary": dict(self.summary),
        }


def deterministic_approval_id(*, capability_id: str, policy_rule_id: str, scope: dict[str, Any]) -> str:
    payload = {
        "capability_id": str(capability_id),
        "policy_rule_id": str(policy_rule_id),
        "scope": {k: scope[k] for k in sorted(scope.keys())},
    }
    blob = encode_typed_value_transport(payload)
    return hashlib.sha256(blob).hexdigest()


def new_approval_request(
    *,
    capability_id: str,
    policy_rule_id: str,
    scope: dict[str, Any],
    ttl_sec: float = 300.0,
    now_mono: float | None = None,
    summary: dict[str, Any] | None = None,
) -> ApprovalRequest:
    nm = float(time.monotonic() if now_mono is None else now_mono)
    ttl = max(1.0, float(ttl_sec))
    aid = deterministic_approval_id(capability_id=capability_id, policy_rule_id=policy_rule_id, scope=scope)
    return ApprovalRequest(
        approval_id=aid,
        capability_id=str(capability_id),
        policy_rule_id=str(policy_rule_id),
        created_at_mono=nm,
        expires_at_mono=nm + ttl,
        status=ApprovalStatus.pending,
        summary=dict(summary or {}),
    )

