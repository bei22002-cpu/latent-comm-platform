from __future__ import annotations

import hashlib
import json
from dataclasses import replace
from pathlib import Path
from typing import Any

from ..config import Settings
from ..orchestrator import Orchestrator
from ..protocol import AgentMessage
from ..effect_log import load_effect_history
from ..policy_log import load_policy_history


def _stable_json_hash(obj: Any) -> str:
    blob = json.dumps(obj, sort_keys=True, separators=(",", ":")).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()


async def wait_task_graph_complete(orch: Orchestrator, task_id: str, *, timeout: float = 5.0) -> None:
    import asyncio
    import time

    from ..task_graph import NodeStatus

    deadline = time.monotonic() + float(timeout)
    while time.monotonic() < deadline:
        g = orch._graphs.get(task_id)
        if g is not None and all(n.status == NodeStatus.done for n in g.nodes.values()):
            return
        await asyncio.sleep(0.02)
    raise TimeoutError(f"task {task_id} did not complete within {timeout}s")


async def wait_until_queue_quiet(orch: Orchestrator, *, timeout: float = 2.0) -> None:
    import asyncio
    import time

    deadline = time.monotonic() + float(timeout)
    while time.monotonic() < deadline:
        if orch.bus._q.empty():
            await asyncio.sleep(0.06)
            if orch.bus._q.empty():
                return
        await asyncio.sleep(0.02)
    raise TimeoutError("event queue did not drain")


async def run_task_and_collect(
    *,
    settings: Settings,
    task_id: str,
    goal: str,
    mode: str = "latent",
) -> dict[str, Any]:
    orch = Orchestrator(settings)
    orch.publish_audit = []
    await orch.init()
    await orch.start()
    await orch.submit_task(task_id=task_id, goal=goal, mode=mode)
    # Let event loop drain.
    await wait_task_graph_complete(orch, task_id, timeout=5.0)
    await wait_until_queue_quiet(orch, timeout=2.0)
    await orch.shutdown()

    audit: list[AgentMessage] = list(orch.publish_audit or [])
    final = audit[-1] if audit else None
    st = dict(orch._task_state.get(task_id, {}))
    g = orch._graphs.get(task_id)
    dag_snapshot: dict[str, Any] = {}
    if g is not None:
        nodes = []
        for nid in sorted(g.nodes.keys()):
            n = g.nodes[nid]
            nodes.append(
                {
                    "id": str(n.id),
                    "status": str(getattr(n.status, "value", n.status)),
                    "assigned_agent": str(getattr(n, "assigned_agent", "")),
                    "speculative": bool(getattr(n, "speculative", False)),
                    "branch_id": str(getattr(n, "branch_id", "") or ""),
                    "parent_node_id": str(getattr(n, "parent_node_id", "") or ""),
                }
            )
        dag_snapshot = {"task_id": str(getattr(g, "task_id", task_id)), "nodes": nodes}
    return {
        "task_id": task_id,
        "final_msg": final.model_dump() if final is not None else None,
        "task_state": st,
        "dag_snapshot": dag_snapshot,
        "metrics": orch.metrics.snapshot(),
    }


def determinism_report(
    *,
    run1: dict[str, Any],
    run2: dict[str, Any],
) -> dict[str, Any]:
    # Compare stable hashes of key outputs.
    h1 = _stable_json_hash(
        {
            "final_msg": run1.get("final_msg"),
            "task_state": run1.get("task_state"),
            "dag_snapshot": run1.get("dag_snapshot"),
        }
    )
    h2 = _stable_json_hash(
        {
            "final_msg": run2.get("final_msg"),
            "task_state": run2.get("task_state"),
            "dag_snapshot": run2.get("dag_snapshot"),
        }
    )
    return {"hash1": h1, "hash2": h2, "match": bool(h1 == h2)}


def hash_effect_log(path: str | None) -> str:
    if not path:
        return ""
    p = Path(path)
    if not p.is_file():
        return ""
    events = [{"t": ev.etype.name, "p": ev.payload} for ev in load_effect_history(p)]
    return _stable_json_hash(events)


def hash_policy_log(path: str | None) -> str:
    if not path:
        return ""
    p = Path(path)
    if not p.is_file():
        return ""
    events = [{"t": ev.etype.name, "p": ev.payload} for ev in load_policy_history(p)]
    return _stable_json_hash(events)


def build_baseline_settings(
    base: Settings,
    *,
    vm_enable: bool | None = None,
    jit_enable: bool | None = None,
    cache_enable: bool | None = None,
    distributed_enable: bool | None = None,
    speculation_enable: bool | None = None,
    effects_enable: bool | None = None,
    policy_enable: bool | None = None,
) -> Settings:
    kw: dict[str, Any] = {}
    if vm_enable is not None:
        kw["use_vm"] = bool(vm_enable)
    if jit_enable is not None:
        kw["vm_jit_enable"] = bool(jit_enable)
    if cache_enable is not None:
        kw["crp_cache_enabled"] = bool(cache_enable)
        kw["vm_bytecode_cache_enabled"] = bool(cache_enable)
    if distributed_enable is not None:
        kw["distributed_enable"] = bool(distributed_enable)
    if speculation_enable is not None:
        kw["speculation_enable"] = bool(speculation_enable)
    if effects_enable is not None:
        kw["effects_enable"] = bool(effects_enable)
    if policy_enable is not None:
        kw["policy_enable"] = bool(policy_enable)
    return replace(base, **kw)

