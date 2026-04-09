from __future__ import annotations

import asyncio
import json
from dataclasses import replace
from pathlib import Path

from latent_comm_platform.agents.base import AgentContext
from latent_comm_platform.agents.executor import ExecutorAgent
from latent_comm_platform.compress import Compressor
from latent_comm_platform.config import Settings
from latent_comm_platform.crp_budget import CRPBudget
from latent_comm_platform.crp_cache import CRPCache
from latent_comm_platform.crp_executor import CRPExecutionEngine
from latent_comm_platform.crp_learning import CRPLearningStore
from latent_comm_platform.crp_optimizer import optimize_crp_atoms
from latent_comm_platform.embeddings.factory import build_embedding_provider
from latent_comm_platform.memory import MemoryStore
from latent_comm_platform.protocol import AgentMessage, CRPAtom, CRPPacket, CRPOp, Intent
from latent_comm_platform.routing import RoutingPolicy


async def _noop_publish(_msg: AgentMessage) -> None:
    return None


async def _graph_advance(_task_id: str, _stage: str) -> None:
    return None


def test_trace_emits_json_when_enabled(tmp_path: Path, capsys) -> None:
    settings = replace(
        Settings(),
        db_path=tmp_path / "tr.sqlite3",
        trace_enabled=True,
        embedding_backend="hash",
        vector_index_backend="none",
    )
    embedder = build_embedding_provider(settings)
    compressor = Compressor()
    mem = MemoryStore(db_path=settings.db_path, embedder=embedder, compressor=compressor, vector_index=None)
    budget = CRPBudget(max_atoms=64, max_bytes=4096)
    router = RoutingPolicy(0.45, 0.3, 0.18)
    learn = CRPLearningStore(db_path=settings.db_path, embedder=embedder)

    ctx = AgentContext(
        embedder=embedder,
        memory=mem,
        settings=settings,
        publish=_noop_publish,
        budget=budget,
        router=router,
        learning=learn,
        get_task_state=lambda _tid: {},
        get_dag=lambda _tid: None,
        graph_advance=_graph_advance,
        merge_parallel_branch=None,
        finalize_task=None,
        crp_engine=CRPExecutionEngine(),
        crp_cache=CRPCache(ttl_sec=60.0, max_entries=32),
        suggest_crp_rewrite=None,
    )
    ex = ExecutorAgent(agent_id="executor", ctx=ctx)
    atoms, _ = optimize_crp_atoms(
        [
            CRPAtom(op=CRPOp.ACTION, args={"v": "CREATE"}),
            CRPAtom(op=CRPOp.TARGET, args={"v": "FILE"}),
        ]
    )
    msg = AgentMessage(
        sender="planner",
        receiver="executor",
        intent=Intent.execute,
        task_id="t_trace",
        crp=CRPPacket(atoms=atoms),
        confidence=0.7,
        requires_response=True,
        meta={"mode": "latent"},
    )

    async def run() -> None:
        await mem.init()
        await learn.init()
        await ex.handle(msg)

    asyncio.run(run())

    err = capsys.readouterr().err
    lines = [ln for ln in err.strip().splitlines() if ln.strip()]
    assert lines, "expected trace lines on stderr"
    rec = json.loads(lines[0])
    assert rec["event"] == "crp_before_optimize"

    # cache_lookup with miss when no cache
    events = [json.loads(ln)["event"] for ln in lines]
    assert "crp_cache_lookup" in events
