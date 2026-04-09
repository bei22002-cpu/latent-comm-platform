from __future__ import annotations

import asyncio
from dataclasses import replace

from latent_comm_platform.config import Settings
from latent_comm_platform.orchestrator import Orchestrator
from latent_comm_platform.protocol import AgentMessage, CRPAtom, CRPOp, CRPPacket, Intent, StateDiff
from latent_comm_platform.task_graph import NodeStatus, TaskDAG


def _mk_orch(*, trace: bool = True, promote_partial: bool = False) -> Orchestrator:
    st = replace(
        Settings(),
        trace_enabled=trace,
        speculation_enable=True,
        speculation_max_branches=2,
        speculation_max_concurrent=2,
        speculation_branch_prob_threshold=0.0,
        speculation_promote_partial=promote_partial,
    )
    return Orchestrator(st)


def _plan_msg(task_id: str) -> AgentMessage:
    return AgentMessage(
        sender="planner",
        receiver="dag_scheduler",
        intent=Intent.plan,
        task_id=task_id,
        crp=CRPPacket(atoms=[CRPAtom(op=CRPOp.OK, args={"p": "1"})]),
        state_diff=StateDiff(),
        confidence=0.9,
        requires_response=True,
        meta={"mode": "latent"},
        embedding=None,
        text=None,
    )


def test_committed_branch_fails_promotes_discarded_success_and_updates_state(capsys) -> None:
    orch = _mk_orch(trace=True)
    task_id = "t1"
    dag = TaskDAG.parallel_two_branches(task_id)
    orch._graphs[task_id] = dag
    dag.mark("plan", NodeStatus.done)

    asyncio.run(orch._fanout_parallel_workers(task_id, _plan_msg(task_id)))
    join = dag.nodes["join1"]
    spec_deps = sorted([d for d in join.dependencies if "~spec~" in d])
    assert len(spec_deps) == 2
    # Make first spec branch the committed one by higher confidence.
    committed = spec_deps[0]
    other = spec_deps[1]

    # Fill join buffer for both speculative branches + required non-spec deps.
    asyncio.run(
        orch._merge_parallel_branch(
            task_id,
            branch_id=committed,
            join_id="join1",
            fragment={"status": "ok", "confidence": 0.9, "estimated_cost": 10},
            crp=CRPPacket(atoms=[CRPAtom(op=CRPOp.OK, args={"b": committed})]),
            state_diff=StateDiff(added={"committed": 1}),
        )
    )
    asyncio.run(
        orch._merge_parallel_branch(
            task_id,
            branch_id=other,
            join_id="join1",
            fragment={"status": "ok", "confidence": 0.5, "estimated_cost": 1},
            crp=CRPPacket(atoms=[CRPAtom(op=CRPOp.OK, args={"b": other})]),
            state_diff=StateDiff(added={"promoted": 1}),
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

    # At this point committed diff applied.
    assert orch.get_task_state(task_id).get("committed") == 1
    assert "promoted" not in orch.get_task_state(task_id)

    # Now committed branch fails later -> promote other.
    out = orch._handle_failed_committed_speculation(
        task_id=task_id, join_id="join1", failed_committed_branch_id=committed, reason="sandbox_limit"
    )
    assert out["action"] == "promote"
    st = orch.get_task_state(task_id)
    assert "committed" not in st
    assert st.get("promoted") == 1

    err = capsys.readouterr().err
    assert "speculation_branch_promoted" in err


def test_failed_commit_no_promotable_triggers_replan(capsys) -> None:
    orch = _mk_orch(trace=True)
    task_id = "t2"
    dag = TaskDAG.parallel_two_branches(task_id)
    orch._graphs[task_id] = dag
    dag.mark("plan", NodeStatus.done)

    asyncio.run(orch._fanout_parallel_workers(task_id, _plan_msg(task_id)))
    join = dag.nodes["join1"]
    spec_deps = sorted([d for d in join.dependencies if "~spec~" in d])
    committed = spec_deps[0]

    # committed branch ok but later fails; other branch exists but has no valid diff / failed.
    asyncio.run(
        orch._merge_parallel_branch(
            task_id,
            branch_id=committed,
            join_id="join1",
            fragment={"status": "ok", "confidence": 0.9, "estimated_cost": 1},
            crp=CRPPacket(atoms=[CRPAtom(op=CRPOp.OK, args={"b": committed})]),
            state_diff=StateDiff(added={"committed": 1}),
        )
    )
    asyncio.run(
        orch._merge_parallel_branch(
            task_id,
            branch_id=spec_deps[1],
            join_id="join1",
            fragment={"status": "failed", "confidence": 0.8, "estimated_cost": 1, "reason": "timeout"},
            crp=CRPPacket(atoms=[CRPAtom(op=CRPOp.FAIL, args={"b": spec_deps[1]})]),
            state_diff=None,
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

    out = orch._handle_failed_committed_speculation(
        task_id=task_id, join_id="join1", failed_committed_branch_id=committed, reason="timeout"
    )
    assert out["action"] == "replan"
    err = capsys.readouterr().err
    assert "speculation_replan_after_failed_commit" in err


def test_multiple_promotable_branches_choose_winner_by_same_score() -> None:
    orch = _mk_orch(trace=False)
    task_id = "t3"
    dag = TaskDAG.parallel_two_branches(task_id)
    orch._graphs[task_id] = dag
    dag.mark("plan", NodeStatus.done)

    asyncio.run(orch._fanout_parallel_workers(task_id, _plan_msg(task_id)))
    join = dag.nodes["join1"]
    spec_deps = sorted([d for d in join.dependencies if "~spec~" in d])
    committed = spec_deps[0]
    b1 = spec_deps[1]

    asyncio.run(
        orch._merge_parallel_branch(
            task_id,
            branch_id=committed,
            join_id="join1",
            fragment={"status": "ok", "confidence": 0.9, "estimated_cost": 1},
            crp=CRPPacket(atoms=[CRPAtom(op=CRPOp.OK, args={"b": committed})]),
            state_diff=StateDiff(added={"committed": 1}),
        )
    )
    asyncio.run(
        orch._merge_parallel_branch(
            task_id,
            branch_id=b1,
            join_id="join1",
            fragment={"status": "ok", "confidence": 0.8, "estimated_cost": 0},
            crp=CRPPacket(atoms=[CRPAtom(op=CRPOp.OK, args={"b": b1})]),
            state_diff=StateDiff(added={"winner": "b1"}),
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

    out = orch._handle_failed_committed_speculation(
        task_id=task_id, join_id="join1", failed_committed_branch_id=committed, reason="fail"
    )
    assert out["action"] == "promote"
    assert orch.get_task_state(task_id).get("winner") == "b1"

