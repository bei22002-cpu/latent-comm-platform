from __future__ import annotations

import asyncio
from dataclasses import replace

from latent_comm_platform.config import Settings
from latent_comm_platform.orchestrator import Orchestrator
from latent_comm_platform.protocol import CRPAtom, CRPOp, CRPPacket, StateDiff
from latent_comm_platform.task_graph import TaskDAG, NodeStatus


def test_speculative_write_effect_is_blocked_and_triggers_replan() -> None:
    st = replace(
        Settings(),
        trace_enabled=False,
        speculation_enable=True,
        effects_enable=True,
        effect_block_speculative_writes=True,
        speculation_max_branches=1,
        speculation_max_concurrent=1,
        speculation_branch_prob_threshold=0.0,
    )
    orch = Orchestrator(st)
    task_id = "t1"
    dag = TaskDAG.parallel_two_branches(task_id)
    orch._graphs[task_id] = dag
    dag.mark("plan", NodeStatus.done)

    # Manually add a speculative node to join deps to hit commit path.
    spec_id = "plan~spec~0~deadbeef"
    dag.add(
        dag.nodes["parallel_a"].__class__(
            id=spec_id,
            dependencies=["plan"],
            assigned_agent="parallel_worker",
            intent=dag.nodes["parallel_a"].intent,
            speculative=True,
            branch_id=spec_id,
            parent_node_id="plan",
            hypothesis_signature="hs",
            branch_group_id="spec_plan",
        )
    )
    dag.nodes["join1"].dependencies = sorted(list(set(dag.nodes["join1"].dependencies + [spec_id])))

    # Provide all deps to trigger join.
    asyncio.run(
        orch._merge_parallel_branch(
            task_id,
            branch_id=spec_id,
            join_id="join1",
            fragment={"status": "ok", "effects": [{"kind": "WRITE_EXTERNAL"}]},
            crp=CRPPacket(atoms=[CRPAtom(op=CRPOp.OK, args={"b": spec_id})]),
            state_diff=StateDiff(added={"unsafe": 1}),
        )
    )
    for bid in ["parallel_a", "parallel_b"]:
        asyncio.run(
            orch._merge_parallel_branch(
                task_id,
                branch_id=bid,
                join_id="join1",
                fragment={"status": "ok"},
                crp=CRPPacket(atoms=[CRPAtom(op=CRPOp.OK, args={"b": bid})]),
            )
        )
    # unsafe diff must not be applied; replan_counter should increment
    stt = orch.get_task_state(task_id)
    assert "unsafe" not in stt
    assert int(stt.get("replan_counter", 0) or 0) >= 1

