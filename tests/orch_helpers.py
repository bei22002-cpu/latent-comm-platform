"""Shared helpers for async orchestrator tests (stdlib only)."""

from __future__ import annotations

import asyncio
import time

from latent_comm_platform.orchestrator import Orchestrator
from latent_comm_platform.task_graph import NodeStatus


async def wait_task_graph_complete(orch: Orchestrator, task_id: str, *, timeout: float = 5.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        g = orch._graphs.get(task_id)
        if g is not None and all(n.status == NodeStatus.done for n in g.nodes.values()):
            return
        await asyncio.sleep(0.02)
    raise TimeoutError(f"task {task_id} did not complete within {timeout}s")


async def wait_until_queue_quiet(orch: Orchestrator, *, timeout: float = 2.0) -> None:
    deadline = time.monotonic() + timeout
    while time.monotonic() < deadline:
        if orch.bus._q.empty():
            await asyncio.sleep(0.06)
            if orch.bus._q.empty():
                return
        await asyncio.sleep(0.02)
    raise TimeoutError("event queue did not drain")
