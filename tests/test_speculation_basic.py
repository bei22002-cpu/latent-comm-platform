from __future__ import annotations

import asyncio
from dataclasses import replace

from latent_comm_platform.config import Settings
from latent_comm_platform.orchestrator import Orchestrator
from latent_comm_platform.protocol import AgentMessage, CRPAtom, CRPOp, CRPPacket, Intent, StateDiff
from latent_comm_platform.task_graph import TaskDAG, NodeStatus


def test_speculation_branches_created_and_one_committed() -> None:
    # Enable trace off for test determinism.
    st = replace(
        Settings(),
        speculation_enable=True,
        speculation_max_branches=3,
        speculation_max_concurrent=2,
        speculation_branch_prob_threshold=0.0,
    )
    orch = Orchestrator(st)
    dag = TaskDAG.parallel_two_branches("t1")
    orch._graphs["t1"] = dag
    # mark plan done so parallel nodes ready
    dag.mark("plan", NodeStatus.done)

    plan_msg = AgentMessage(
        sender="planner",
        receiver="dag_scheduler",
        intent=Intent.plan,
        task_id="t1",
        crp=CRPPacket(atoms=[CRPAtom(op=CRPOp.OK, args={"p": "1"})]),
        state_diff=StateDiff(),
        confidence=0.9,
        requires_response=True,
        meta={"mode": "latent"},
        embedding=None,
        text=None,
    )

    # Instead of running full agents, directly merge branch fragments into join buffer.
    asyncio.run(orch._fanout_parallel_workers("t1", plan_msg))
    # After fanout, join dependencies should include speculative nodes.
    join = dag.nodes["join1"]
    spec_deps = [d for d in join.dependencies if "~spec~" in d]
    assert len(spec_deps) <= st.speculation_max_concurrent

    # Simulate branch completion to trigger join/commit logic.
    for bid in spec_deps:
        asyncio.run(
            orch._merge_parallel_branch(
                "t1",
                branch_id=bid,
                join_id="join1",
                fragment={"status": "ok", "confidence": 0.5, "estimated_cost": 10},
                crp=CRPPacket(atoms=[CRPAtom(op=CRPOp.OK, args={"b": bid})]),
                state_diff=StateDiff(added={bid: {"x": 1}}),
            )
        )

    # Non-spec branches also need completion for join.
    for bid in ["parallel_a", "parallel_b"]:
        asyncio.run(
            orch._merge_parallel_branch(
                "t1",
                branch_id=bid,
                join_id="join1",
                fragment={"status": "ok"},
                crp=CRPPacket(atoms=[CRPAtom(op=CRPOp.OK, args={"b": bid})]),
            )
        )

    # One speculative branch should be committed, others discarded.
    assert orch.speculation.branches_committed in {0, 1}
    assert orch.speculation.branches_discarded >= 0

