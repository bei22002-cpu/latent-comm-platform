from __future__ import annotations

from dataclasses import replace

from latent_comm_platform.config import Settings
from latent_comm_platform.orchestrator import Orchestrator


def test_constraint_violation_triggers_replan_counter() -> None:
    st = replace(Settings(), speculation_enable=True, speculation_replan_max=2)
    orch = Orchestrator(st)
    r1 = orch.trigger_replan(task_id="t1", reason="constraint_violation", detail="x")
    r2 = orch.trigger_replan(task_id="t1", reason="constraint_violation", detail="x")
    assert r1["replan_counter"] == 1
    assert r2["replan_counter"] == 2

