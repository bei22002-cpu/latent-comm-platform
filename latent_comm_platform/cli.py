# Copyright (c) 2026 John Beimfohr. All rights reserved.
from __future__ import annotations

import asyncio
import time

import typer
from rich import print as rprint

from .config import get_settings
from .orchestrator import Orchestrator


app = typer.Typer(no_args_is_help=True, add_completion=False)


@app.callback()
def _root() -> None:
    """
    Latent/structured-first multi-agent platform CLI.
    """


@app.command("demo")
def demo_cmd(task: str, mode: str = "latent") -> None:
    """
    Run a minimal multi-agent workflow locally (CPU-only).
    """

    async def _run() -> None:
        settings = get_settings()
        orch = Orchestrator(settings=settings)
        await orch.init()
        await orch.start()
        task_id = "demo-" + str(int(time.time()))
        await orch.submit_task(task_id=task_id, goal=task, mode=mode)

        # Wait briefly for event-driven propagation (no agent loops).
        await asyncio.sleep(0.5)

        state = orch.get_task_state(task_id)
        rprint({"task_id": task_id, "state": state, "cost": orch.cost.snapshot()})

        q = orch.embedder.encode(task)
        items = await orch.memory.semantic_search(query_embedding=q, top_k=5, task_id=task_id)
        rprint({"memory_top": [i.payload for i in items]})

        await orch.shutdown()

    asyncio.run(_run())


@app.command("version")
def version_cmd() -> None:
    rprint({"version": "0.1.0"})


def main() -> None:
    app()


if __name__ == "__main__":
    main()

