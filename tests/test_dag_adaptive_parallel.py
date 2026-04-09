from __future__ import annotations

import asyncio
from dataclasses import replace
from pathlib import Path

from latent_comm_platform.agents.parallel_worker import ParallelWorkerAgent
from latent_comm_platform.config import Settings
from latent_comm_platform.orchestrator import Orchestrator
from latent_comm_platform.parallel_policy import ParallelPolicy
from latent_comm_platform.task_graph import NodeStatus

from orch_helpers import wait_task_graph_complete, wait_until_queue_quiet


def test_adaptive_parallel_join_and_branches(tmp_path: Path) -> None:
    async def body() -> None:
        dispatched: list[str] = []
        orig_handle = ParallelWorkerAgent.handle

        async def counting_handle(self, msg):
            dispatched.append(str(msg.meta.get("dag_node_id", "")))
            return await orig_handle(self, msg)

        ParallelWorkerAgent.handle = counting_handle  # type: ignore[method-assign]

        try:
            settings = replace(
                Settings(),
                db_path=tmp_path / "dag.sqlite3",
                dag_adaptive_parallel=True,
                dag_use_parallel_graph=False,
                crp_cache_enabled=False,
                llm_enable=False,
                latent_only=True,
                vector_index_backend="none",
            )
            orch = Orchestrator(settings=settings)
            orch.parallel_policy = ParallelPolicy(atom_threshold=1)
            await orch.init()
            await orch.start()

            tid = "par_t1"
            goal = "build fastapi health endpoint"
            await orch.submit_task(task_id=tid, goal=goal, mode="latent")
            await wait_task_graph_complete(orch, tid)

            st = orch.get_task_state(tid)
            assert st.get("dag_schedule") == "parallel"
            assert "parallel_join" in st
            branches = st["parallel_join"]
            assert "parallel_a" in branches and "parallel_b" in branches

            g = orch._graphs[tid]
            assert g.nodes["parallel_a"].status == NodeStatus.done
            assert g.nodes["parallel_b"].status == NodeStatus.done
            assert g.nodes["join1"].status == NodeStatus.done
            assert set(dispatched) >= {"parallel_a", "parallel_b"}

            await orch.shutdown()
        finally:
            ParallelWorkerAgent.handle = orig_handle  # type: ignore[method-assign]

    asyncio.run(body())


def test_parallel_branch_failure_isolated(tmp_path: Path) -> None:
    async def body() -> None:
        orig_handle = ParallelWorkerAgent.handle

        async def flaky_handle(self, msg):
            if msg.meta.get("dag_node_id") == "parallel_b":
                dag = self.ctx.get_dag(msg.task_id)
                if dag is not None:
                    dag.mark("parallel_b", NodeStatus.failed)
                raise RuntimeError("simulated_branch_failure")
            return await orig_handle(self, msg)

        ParallelWorkerAgent.handle = flaky_handle  # type: ignore[method-assign]

        try:
            settings = replace(
                Settings(),
                db_path=tmp_path / "fail.sqlite3",
                dag_adaptive_parallel=True,
                crp_cache_enabled=False,
                llm_enable=False,
                latent_only=True,
                vector_index_backend="none",
            )
            orch = Orchestrator(settings=settings)
            orch.parallel_policy = ParallelPolicy(atom_threshold=1)
            orch.bus.suppress_handler_errors = True
            await orch.init()
            await orch.start()

            tid = "par_fail"
            await orch.submit_task(
                task_id=tid,
                goal="build fastapi health endpoint",
                mode="latent",
            )
            await wait_until_queue_quiet(orch)

            g = orch._graphs[tid]
            assert g.nodes["parallel_b"].status == NodeStatus.failed
            assert g.nodes["parallel_a"].status == NodeStatus.done
            assert g.nodes["join1"].status != NodeStatus.done

            await orch.shutdown()
        finally:
            ParallelWorkerAgent.handle = orig_handle  # type: ignore[method-assign]

    asyncio.run(body())
