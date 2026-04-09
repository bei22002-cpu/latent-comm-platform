from __future__ import annotations

from latent_comm_platform.distributed.cluster_registry import WorkerCapabilities
from latent_comm_platform.distributed.membership import MembershipState


def test_membership_transitions_are_explicit_and_deterministic() -> None:
    ms = MembershipState()
    caps = WorkerCapabilities(vm=True, jit=False, engine=True, bytecode_cache=True, prefix_cache=False)
    ms.register_member("w0", host="127.0.0.1", port=1, schema_bundle={"a": "1"}, capabilities=caps, now_mono=10.0)
    m = ms.get("w0")
    assert m is not None
    assert m.status == "joining"

    ms.activate_member("w0", now_mono=11.0)
    assert ms.get("w0").status == "active"  # type: ignore[union-attr]

    ms.assign("w0", "cid1")
    assert "cid1" in ms.get("w0").assigned_work_units  # type: ignore[union-attr]

    ms.complete("w0", "cid1")
    assert "cid1" not in ms.get("w0").assigned_work_units  # type: ignore[union-attr]

    ms.mark_member_draining("w0")
    assert ms.get("w0").status == "draining"  # type: ignore[union-attr]

    ms.mark_member_offline("w0")
    assert ms.get("w0").status == "offline"  # type: ignore[union-attr]


def test_membership_rejection_clears_assignments() -> None:
    ms = MembershipState()
    caps = WorkerCapabilities()
    ms.register_member("w1", host="h", port=2, schema_bundle={}, capabilities=caps, now_mono=1.0)
    ms.activate_member("w1", now_mono=2.0)
    ms.assign("w1", "cidX")
    ms.reject_member("w1", code="INCOMPATIBLE", detail="nope")
    m = ms.get("w1")
    assert m is not None
    assert m.status == "rejected"
    assert m.assigned_work_units == set()

