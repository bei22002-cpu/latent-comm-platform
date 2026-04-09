from __future__ import annotations

from dataclasses import replace

from latent_comm_platform.config import Settings
from latent_comm_platform.speculation import SpeculationManager


def test_budget_enforces_max_branches_and_concurrency() -> None:
    st = replace(
        Settings(),
        speculation_enable=True,
        speculation_max_branches=10,
        speculation_max_concurrent=2,
        speculation_branch_prob_threshold=0.0,
        speculation_budget_ms=1,
    )
    sm = SpeculationManager(st)
    branches = sm.create_branches(task_id="t", parent_node_id="plan", plan_fp="pf")
    assert len(branches) <= 10
    chosen = sm.schedule_branches(branches)
    assert len(chosen) == 2

