from __future__ import annotations

from latent_comm_platform.capabilities import CapabilityKind, build_capability, capability_fingerprint


def test_capability_id_deterministic() -> None:
    c1 = build_capability(kind=CapabilityKind.MODEL_CALL, target="llama_cpp:x", scope={"task_id": "t1"})
    c2 = build_capability(kind=CapabilityKind.MODEL_CALL, target="llama_cpp:x", scope={"task_id": "t1"})
    assert c1.capability_id == c2.capability_id


def test_capability_fingerprint_changes_with_constraints() -> None:
    f1 = capability_fingerprint(
        kind=CapabilityKind.NETWORK_CALL,
        target="host:a",
        scope={"task_id": "t1"},
        constraints={"port": 1},
        requires_approval=False,
        risk_level="low",
    )
    f2 = capability_fingerprint(
        kind=CapabilityKind.NETWORK_CALL,
        target="host:a",
        scope={"task_id": "t1"},
        constraints={"port": 2},
        requires_approval=False,
        risk_level="low",
    )
    assert f1 != f2

