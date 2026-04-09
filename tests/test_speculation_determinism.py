from __future__ import annotations

from dataclasses import replace

from latent_comm_platform.config import Settings
from latent_comm_platform.speculation import SpeculationManager


def test_same_input_yields_same_branch_decisions() -> None:
    st = replace(
        Settings(),
        speculation_enable=True,
        speculation_max_branches=4,
        speculation_max_concurrent=3,
        speculation_branch_prob_threshold=0.0,
    )
    sm1 = SpeculationManager(st)
    sm2 = SpeculationManager(st)
    b1 = sm1.create_branches(task_id="t", parent_node_id="plan", plan_fp="pf")
    b2 = sm2.create_branches(task_id="t", parent_node_id="plan", plan_fp="pf")
    assert [x.branch_id for x in b1] == [x.branch_id for x in b2]
    c1 = sm1.schedule_branches(b1)
    c2 = sm2.schedule_branches(b2)
    assert [x.branch_id for x in c1] == [x.branch_id for x in c2]

