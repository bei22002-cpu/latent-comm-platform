from __future__ import annotations

import asyncio
import hashlib
from dataclasses import replace
from pathlib import Path

from latent_comm_platform.config import Settings
from latent_comm_platform.crp_compiler import compile_nl_to_crp
from latent_comm_platform.crp_exec_cache import execution_cache_fingerprint
from latent_comm_platform.crp_optimizer import optimize_crp_atoms
from latent_comm_platform.latent_validation import validate_strict_symbolic_atoms
from latent_comm_platform.orchestrator import Orchestrator
from latent_comm_platform.protocol import CRPAtom, CRPPacket, CRPOp, Intent

from orch_helpers import wait_task_graph_complete

_PLANNER_STEPS = [
    {"id": "s1", "do": "decompose", "obj": "task"},
    {"id": "s2", "do": "execute", "obj": "minimal"},
    {"id": "s3", "do": "critique", "obj": "result"},
    {"id": "s4", "do": "persist", "obj": "outcome"},
]


def _goal_fp(goal: str) -> str:
    return hashlib.blake2b(goal.encode("utf-8"), digest_size=8).hexdigest()


def _executor_work_packet(orch: Orchestrator, task_id: str, goal: str) -> CRPPacket:
    """Mirror planner + executor optimize path for deterministic fingerprint checks."""

    gf = _goal_fp(goal)
    atoms: list[CRPAtom] = list(compile_nl_to_crp(goal))
    atoms.insert(0, CRPAtom(op=CRPOp.GOAL, args={"fp": gf}))
    for s in _PLANNER_STEPS:
        atoms.append(CRPAtom(op=CRPOp.STEP, args=s))
    pkt0 = CRPPacket(atoms=atoms)
    pkt0, _ = orch.budget.enforce(pkt0)
    opt, _ = optimize_crp_atoms(list(pkt0.atoms))
    return CRPPacket(atoms=opt)


def test_linear_dag_nl_compile_cache_and_state(tmp_path: Path) -> None:
    async def body() -> None:
        settings = replace(
            Settings(),
            db_path=tmp_path / "i.sqlite3",
            dag_adaptive_parallel=True,
            dag_use_parallel_graph=False,
            crp_cache_enabled=True,
            crp_learning_rewrite=False,
            llm_enable=False,
            latent_only=True,
            strict_symbolic_mode=False,
            vector_index_backend="none",
        )
        orch = Orchestrator(settings=settings)
        await orch.init()
        await orch.start()

        tid = "integ_linear"
        goal = "build fastapi health endpoint"

        await orch.submit_task(task_id=tid, goal=goal, mode="latent")
        await wait_task_graph_complete(orch, tid)

        st = orch.get_task_state(tid)
        assert st.get("dag_schedule") == "sequential"
        assert st.get("critique", {}).get("ok") is True

        pk = _executor_work_packet(orch, tid, goal)
        inner_a = pk.fingerprint_stable(intent=Intent.execute, task_id=tid, state_diff=None)
        inner_b = pk.fingerprint_stable(intent=Intent.execute, task_id=tid, state_diff=None)
        assert inner_a == inner_b
        k_expect = execution_cache_fingerprint(
            schema_version=settings.crp_exec_cache_schema,
            pkt=pk,
            intent=Intent.execute,
            task_id=tid,
            state_diff=None,
        )
        assert k_expect in orch.crp_cache._data

        snap1 = orch.metrics_snapshot()
        assert snap1["llm_calls"] == 0
        assert snap1["crp_cache"]["hit_count"] == 0

        critique1 = dict(st.get("critique", {}))
        result1 = dict(st.get("result", {}))

        await orch.submit_task(task_id=tid, goal=goal, mode="latent")
        await wait_task_graph_complete(orch, tid)

        snap2 = orch.metrics_snapshot()
        assert snap2["crp_cache"]["hit_count"] >= 1
        assert snap2["llm_calls"] == 0

        st2 = orch.get_task_state(tid)
        assert dict(st2.get("critique", {})) == critique1
        assert dict(st2.get("result", {})) == result1

        if len(orch.metrics.latencies_ms) >= 2:
            assert orch.metrics.latencies_ms[-1] <= orch.metrics.latencies_ms[-2] * 4 + 600

        await orch.shutdown()

    asyncio.run(body())


def test_strict_symbolic_no_text_on_audit(tmp_path: Path) -> None:
    async def body() -> None:
        settings = replace(
            Settings(),
            db_path=tmp_path / "s.sqlite3",
            dag_adaptive_parallel=True,
            dag_use_parallel_graph=False,
            crp_cache_enabled=True,
            llm_enable=False,
            latent_only=True,
            strict_symbolic_mode=True,
            vector_index_backend="none",
        )
        orch = Orchestrator(settings=settings)
        orch.publish_audit = []
        await orch.init()
        await orch.start()

        tid = "strict_t"
        await orch.submit_task(task_id=tid, goal="build fastapi health endpoint", mode="latent")
        await wait_task_graph_complete(orch, tid)

        for m in orch.publish_audit:
            assert m.text is None or not str(m.text).strip()
            if m.crp is not None:
                validate_strict_symbolic_atoms(m.crp.atoms)

        await orch.shutdown()

    asyncio.run(body())
