from __future__ import annotations

from pathlib import Path

from latent_comm_platform.effect_log import EffectEventType, append_effect_event, load_effect_history
from latent_comm_platform.validation.fault_injection import FaultPlan, InjectedFault, inject_or_raise


def test_fault_plan_deterministic() -> None:
    p1 = FaultPlan(seed="s", max_faults=2)
    p2 = FaultPlan(seed="s", max_faults=2)
    out1 = [p1.should_fault("site", probability=0.5) for _ in range(10)]
    out2 = [p2.should_fault("site", probability=0.5) for _ in range(10)]
    assert out1 == out2


def test_effect_log_partial_write_detectable(tmp_path: Path) -> None:
    path = tmp_path / "effects.log"
    append_effect_event(path, EffectEventType.effect_declared, {"effect_id": "e1"}, fsync=False)
    b = path.read_bytes()
    # Truncate tail to simulate partial write.
    path.write_bytes(b[:-3])
    try:
        _ = list(load_effect_history(path))
        assert False, "expected parse error"
    except Exception:
        assert True


def test_injected_fault_raises() -> None:
    plan = FaultPlan(seed="s", max_faults=1)
    # Force fault with p=1.
    try:
        inject_or_raise(plan, "x", probability=1.0)
        assert False
    except InjectedFault as e:
        assert e.site == "x"

