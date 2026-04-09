from __future__ import annotations

import argparse
import json
import statistics
import time
from dataclasses import replace
from pathlib import Path
from typing import Any

from latent_comm_platform.config import Settings
from latent_comm_platform.orchestrator import Orchestrator
from latent_comm_platform.validation.determinism_check import wait_task_graph_complete, wait_until_queue_quiet


async def run_once(settings: Settings, *, task_id: str, goal: str) -> dict[str, Any]:
    orch = Orchestrator(settings)
    await orch.init()
    await orch.start()
    t0 = time.perf_counter()
    await orch.submit_task(task_id=task_id, goal=goal, mode="latent")
    await wait_task_graph_complete(orch, task_id, timeout=8.0)
    await wait_until_queue_quiet(orch, timeout=2.0)
    dt = (time.perf_counter() - t0) * 1000.0
    dist = orch.metrics.snapshot().get("distributed", {})
    await orch.shutdown()
    return {"latency_ms": dt, "distributed": dist}


async def main_async(args: argparse.Namespace) -> dict[str, Any]:
    # Local distributed uses local worker pool; bounded.
    base = replace(
        Settings(),
        distributed_enable=True,
        distributed_mode="local",
        distributed_workers=2,
        distributed_max_retries=1,
        llm_enable=False,
        effects_enable=False,
        model_effects_enable=False,
        policy_enable=False,
        speculation_enable=True,
        speculation_max_branches=2,
        speculation_max_concurrent=1,
        speculation_budget_ms=30,
        speculation_branch_prob_threshold=0.0,
    )

    lat: list[float] = []
    dist_last: dict[str, Any] = {}
    for i in range(int(args.iters)):
        r = await run_once(base, task_id=f"d{i}", goal=str(args.goal))
        lat.append(float(r["latency_ms"]))
        dist_last = dict(r.get("distributed") or {})

    return {
        "bench": "distributed_execution",
        "iters": int(args.iters),
        "p50_ms": sorted(lat)[len(lat) // 2] if lat else 0.0,
        "p95_ms": sorted(lat)[max(0, int(round((len(lat) - 1) * 0.95)))] if lat else 0.0,
        "avg_ms": statistics.mean(lat) if lat else 0.0,
        "distributed_last": dist_last,
    }


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--iters", type=int, default=15)
    ap.add_argument("--goal", type=str, default="build a fastapi endpoint for health")
    ap.add_argument("--out", type=str, default="")
    args = ap.parse_args()
    import asyncio

    out = asyncio.run(main_async(args))
    print(json.dumps(out, sort_keys=True, indent=2))
    print(f"summary: p50={out['p50_ms']:.2f}ms p95={out['p95_ms']:.2f}ms avg={out['avg_ms']:.2f}ms iters={out['iters']}")
    if args.out:
        p = Path(args.out)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(out, sort_keys=True, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()

