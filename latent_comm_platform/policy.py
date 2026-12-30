# Copyright (c) 2026 John Beimfohr. All rights reserved.
from __future__ import annotations

from dataclasses import dataclass, field
from enum import Enum
from pathlib import Path
from typing import Any

from .approvals import new_approval_request
from .capabilities import CapabilityDescriptor, CapabilityKind, build_capability
from .effects import EffectDescriptor, EffectKind
from .policy_log import PolicyEventType, append_policy_event


class PolicyDecision(str, Enum):
    ALLOW = "ALLOW"
    DENY = "DENY"
    REQUIRE_APPROVAL = "REQUIRE_APPROVAL"
    ALLOW_WITH_CONSTRAINTS = "ALLOW_WITH_CONSTRAINTS"


@dataclass(frozen=True)
class PolicyRule:
    rule_id: str
    kinds: set[CapabilityKind] | None
    target_prefix: str | None
    subject_constraints: dict[str, Any]
    decision: PolicyDecision
    constraints: dict[str, Any] = field(default_factory=dict)
    priority: int = 0

    def matches(self, cap: CapabilityDescriptor, subject: dict[str, Any]) -> bool:
        if self.kinds is not None and cap.kind not in self.kinds:
            return False
        if self.target_prefix is not None and not str(cap.target).startswith(str(self.target_prefix)):
            return False
        for k, v in sorted(self.subject_constraints.items()):
            if subject.get(k) != v:
                return False
        return True


@dataclass
class PolicyEngine:
    settings: Any
    rules: list[PolicyRule] = field(default_factory=list)
    log_path: Path | None = None

    def __post_init__(self) -> None:
        if self.log_path is None:
            lp = getattr(self.settings, "policy_log_path", None)
            self.log_path = Path(lp) if lp else None
        if not self.rules:
            self.rules = self._default_rules()

    def _default_rules(self) -> list[PolicyRule]:
        # Safe + backward compatible: allow by default, but optionally require approval for writes.
        req_w = bool(getattr(self.settings, "policy_require_approval_for_writes", False))
        allow_spec_model = bool(getattr(self.settings, "policy_allow_speculative_model_calls", False))
        allow_spec_writes = bool(getattr(self.settings, "policy_allow_speculative_writes", False))
        out: list[PolicyRule] = []
        if req_w:
            out.append(
                PolicyRule(
                    rule_id="req_approval_writes",
                    kinds={CapabilityKind.WRITE_EXTERNAL, CapabilityKind.STATEFUL_TOOL, CapabilityKind.CACHE_MUTATION},
                    target_prefix=None,
                    subject_constraints={},
                    decision=PolicyDecision.REQUIRE_APPROVAL,
                    priority=100,
                )
            )
        # Speculation safety defaults.
        if not allow_spec_model:
            out.append(
                PolicyRule(
                    rule_id="deny_speculative_model_calls",
                    kinds={CapabilityKind.MODEL_CALL},
                    target_prefix=None,
                    subject_constraints={"runtime_mode": "speculative"},
                    decision=PolicyDecision.DENY,
                    priority=90,
                )
            )
        if not allow_spec_writes:
            out.append(
                PolicyRule(
                    rule_id="deny_speculative_writes",
                    kinds={CapabilityKind.WRITE_EXTERNAL, CapabilityKind.STATEFUL_TOOL},
                    target_prefix=None,
                    subject_constraints={"runtime_mode": "speculative"},
                    decision=PolicyDecision.DENY,
                    priority=95,
                )
            )
        return out

    def _default_mode(self) -> PolicyDecision:
        m = str(getattr(self.settings, "policy_default_mode", "allow")).lower().strip()
        return PolicyDecision.ALLOW if m == "allow" else PolicyDecision.DENY

    def evaluate_capability(self, cap: CapabilityDescriptor, *, subject: dict[str, Any]) -> tuple[PolicyDecision, dict[str, Any]]:
        """
        Deterministic evaluation: highest priority rule wins; tie-break by rule_id.
        Returns (decision, audit_meta).
        """
        subj = {k: subject[k] for k in sorted(subject.keys())}
        matches = [r for r in self.rules if r.matches(cap, subj)]
        matches.sort(key=lambda r: (-int(r.priority), str(r.rule_id)))
        chosen = matches[0] if matches else None
        decision = chosen.decision if chosen is not None else self._default_mode()
        meta = {
            "capability_id": cap.capability_id,
            "kind": cap.kind.value,
            "target": cap.target,
            "decision": decision.value,
            "rule_id": str(chosen.rule_id) if chosen is not None else "",
            "priority": int(chosen.priority) if chosen is not None else -1,
            "constraints": dict(chosen.constraints) if chosen is not None else {},
            "subject": subj,
        }
        if self.log_path is not None and bool(getattr(self.settings, "policy_enable", False)):
            append_policy_event(self.log_path, PolicyEventType.policy_checked, meta, fsync=False)
            ev = {
                PolicyDecision.ALLOW: PolicyEventType.policy_allowed,
                PolicyDecision.DENY: PolicyEventType.policy_denied,
                PolicyDecision.REQUIRE_APPROVAL: PolicyEventType.policy_requires_approval,
                PolicyDecision.ALLOW_WITH_CONSTRAINTS: PolicyEventType.policy_allowed,
            }[decision]
            append_policy_event(self.log_path, ev, meta, fsync=False)
        return decision, meta

    def evaluate_effect(self, eff: EffectDescriptor, *, subject: dict[str, Any]) -> tuple[PolicyDecision, CapabilityDescriptor, dict[str, Any]]:
        km = {
            EffectKind.MODEL_CALL: CapabilityKind.MODEL_CALL,
            EffectKind.READ_EXTERNAL: CapabilityKind.READ_EXTERNAL,
            EffectKind.WRITE_EXTERNAL: CapabilityKind.WRITE_EXTERNAL,
            EffectKind.NETWORK_CALL: CapabilityKind.NETWORK_CALL,
            EffectKind.STATEFUL_TOOL: CapabilityKind.STATEFUL_TOOL,
        }
        kind = km.get(eff.kind, CapabilityKind.STATEFUL_TOOL)
        cap = build_capability(kind=kind, target=str(eff.target), scope=subject, constraints={}, requires_approval=False, risk_level="medium")
        d, meta = self.evaluate_capability(cap, subject=subject)
        return d, cap, meta

    def evaluate_model_call(
        self,
        *,
        model_provider: str,
        model_name: str,
        subject: dict[str, Any],
        constraints: dict[str, Any] | None = None,
        risk_level: str = "medium",
    ) -> tuple[PolicyDecision, CapabilityDescriptor, dict[str, Any]]:
        cap = build_capability(
            kind=CapabilityKind.MODEL_CALL,
            target=f"{model_provider}:{model_name}",
            scope=subject,
            constraints=dict(constraints or {}),
            requires_approval=False,
            risk_level=risk_level,
        )
        d, meta = self.evaluate_capability(cap, subject=subject)
        return d, cap, meta

    def evaluate_dispatch(
        self,
        *,
        worker_id: str,
        subject: dict[str, Any],
    ) -> tuple[PolicyDecision, CapabilityDescriptor, dict[str, Any]]:
        cap = build_capability(
            kind=CapabilityKind.DISTRIBUTED_DISPATCH,
            target=str(worker_id),
            scope=subject,
            constraints={},
            requires_approval=False,
            risk_level="low",
        )
        d, meta = self.evaluate_capability(cap, subject=subject)
        return d, cap, meta

    def approval_request_if_needed(
        self,
        *,
        decision: PolicyDecision,
        capability_id: str,
        rule_id: str,
        scope: dict[str, Any],
    ) -> Any | None:
        if decision != PolicyDecision.REQUIRE_APPROVAL:
            return None
        if not bool(getattr(self.settings, "approvals_enable", False)):
            return new_approval_request(capability_id=capability_id, policy_rule_id=rule_id, scope=scope, ttl_sec=60.0)
        return new_approval_request(capability_id=capability_id, policy_rule_id=rule_id, scope=scope, ttl_sec=300.0)

