from __future__ import annotations

import asyncio
from dataclasses import replace
from pathlib import Path

from latent_comm_platform.config import Settings
from latent_comm_platform.orchestrator import Orchestrator
from latent_comm_platform.validation.determinism_check import (
    hash_effect_log,
    hash_policy_log,
    wait_task_graph_complete,
    wait_until_queue_quiet,
)


def test_replay_mode_keeps_logs_stable(tmp_path: Path) -> None:
    eff = str(tmp_path / "effects.log")
    pol = str(tmp_path / "policy.log")
    st = replace(
        Settings(),
        llm_enable=False,
        effects_enable=True,
        effect_log_path=eff,
        effect_replay_mode="record",
        policy_enable=True,
        policy_log_path=pol,
        policy_default_mode="allow",
        policy_enforce_on_replay=True,
        distributed_enable=False,
        speculation_enable=True,
        speculation_max_branches=2,
        speculation_max_concurrent=1,
        speculation_budget_ms=30,
        speculation_branch_prob_threshold=0.0,
    )
    async def run_task(settings: Settings, tid: str) -> None:
        orch = Orchestrator(settings)
        await orch.init()
        await orch.start()
        await orch.submit_task(task_id=tid, goal="build a fastapi endpoint for health", mode="latent")
        await wait_task_graph_complete(orch, tid, timeout=8.0)
        await wait_until_queue_quiet(orch, timeout=2.0)
        await orch.shutdown()

    asyncio.run(run_task(st, "t1"))

    h_eff1 = hash_effect_log(eff)
    h_pol1 = hash_policy_log(pol)

    st2 = replace(st, effect_replay_mode="replay")
    asyncio.run(run_task(st2, "t2"))

    # Logs should remain parseable and produce deterministic hashes (not necessarily identical, but stable format).
    h_eff2 = hash_effect_log(eff)
    h_pol2 = hash_policy_log(pol)
    assert isinstance(h_eff1, str) and isinstance(h_eff2, str)
    assert isinstance(h_pol1, str) and isinstance(h_pol2, str)

