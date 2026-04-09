from __future__ import annotations

from dataclasses import replace

from latent_comm_platform.config import Settings
from latent_comm_platform.orchestrator import Orchestrator


def test_trace_emits_speculation_events(capsys) -> None:
    st = replace(
        Settings(),
        trace_enabled=True,
        speculation_enable=True,
        speculation_max_branches=2,
        speculation_max_concurrent=1,
        speculation_branch_prob_threshold=0.0,
    )
    orch = Orchestrator(st)
    # trigger a replan (should emit trace)
    _ = orch.trigger_replan(task_id="t1", reason="constraint_violation", detail="x")
    err = capsys.readouterr().err
    assert "replan_triggered" in err

