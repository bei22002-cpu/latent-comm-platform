from __future__ import annotations

import uuid
from typing import Any

from fastapi import FastAPI
from pydantic import BaseModel, Field

from ..config import get_settings
from ..orchestrator import Orchestrator


app = FastAPI(title="Latent Communication Platform", version="0.1.0")

settings = get_settings()
orch = Orchestrator(settings=settings)


class SubmitTaskReq(BaseModel):
    goal: str = Field(min_length=1, max_length=10_000)
    mode: str = Field(default="latent", pattern="^(latent|text)$")


class SubmitTaskResp(BaseModel):
    task_id: str


@app.on_event("startup")
async def _startup() -> None:
    await orch.init()
    await orch.start()


@app.on_event("shutdown")
async def _shutdown() -> None:
    await orch.shutdown()


@app.get("/health")
async def health() -> dict[str, Any]:
    return {
        "ok": True,
        "bus": orch.bus.stats(),
        "cost": orch.cost.snapshot(),
        "metrics": orch.metrics_snapshot(),
        "embedding_backend": orch.settings.embedding_backend,
        "vector_backend": orch.settings.vector_index_backend,
    }


@app.post("/tasks", response_model=SubmitTaskResp)
async def submit_task(req: SubmitTaskReq) -> SubmitTaskResp:
    task_id = str(uuid.uuid4())
    await orch.submit_task(task_id=task_id, goal=req.goal, mode=req.mode)
    return SubmitTaskResp(task_id=task_id)


@app.get("/tasks/{task_id}")
async def get_task(task_id: str) -> dict[str, Any]:
    state = orch.get_task_state(task_id)
    return {
        "task_id": task_id,
        "state": state,
        "cost": orch.cost.snapshot(),
        "metrics": orch.metrics_snapshot(),
    }

