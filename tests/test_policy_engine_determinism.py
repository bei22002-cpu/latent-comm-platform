from __future__ import annotations

from dataclasses import replace

from latent_comm_platform.capabilities import CapabilityKind, build_capability
from latent_comm_platform.config import Settings
from latent_comm_platform.policy import PolicyDecision, PolicyEngine, PolicyRule


def test_policy_engine_rule_order_deterministic() -> None:
    st = replace(Settings(), policy_enable=True, policy_default_mode="deny")
    pe = PolicyEngine(
        st,
        rules=[
            PolicyRule(
                rule_id="a",
                kinds={CapabilityKind.MODEL_CALL},
                target_prefix=None,
                subject_constraints={},
                decision=PolicyDecision.ALLOW,
                priority=10,
            ),
            PolicyRule(
                rule_id="b",
                kinds={CapabilityKind.MODEL_CALL},
                target_prefix=None,
                subject_constraints={},
                decision=PolicyDecision.DENY,
                priority=10,
            ),
        ],
        log_path=None,
    )
    cap = build_capability(kind=CapabilityKind.MODEL_CALL, target="llama_cpp:x", scope={"task_id": "t1"})
    d1, m1 = pe.evaluate_capability(cap, subject={"task_id": "t1"})
    d2, m2 = pe.evaluate_capability(cap, subject={"task_id": "t1"})
    assert d1 == d2
    # Tie-break is rule_id lexicographic (a wins).
    assert d1 == PolicyDecision.ALLOW
    assert m1["rule_id"] == "a"
    assert m2["rule_id"] == "a"

