from __future__ import annotations

import asyncio
from dataclasses import replace

from latent_comm_platform.config import Settings
from latent_comm_platform.validation.determinism_check import determinism_report, run_task_and_collect


def test_determinism_harness_same_input_same_hash() -> None:
    st = replace(
        Settings(),
        llm_enable=False,
        effects_enable=False,
        model_effects_enable=False,
        policy_enable=False,
        distributed_enable=False,
        speculation_enable=True,
        speculation_max_branches=2,
        speculation_max_concurrent=1,
        speculation_budget_ms=30,
        speculation_branch_prob_threshold=0.0,
    )
    # Determinism is defined for identical semantic inputs including task_id.
    r1 = asyncio.run(run_task_and_collect(settings=st, task_id="t1", goal="build a fastapi endpoint for health"))
    r2 = asyncio.run(run_task_and_collect(settings=st, task_id="t1", goal="build a fastapi endpoint for health"))
    rep = determinism_report(run1=r1, run2=r2)
    assert rep["match"] is True

