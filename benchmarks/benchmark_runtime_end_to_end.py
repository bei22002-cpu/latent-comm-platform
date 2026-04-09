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


def _pct(vals: list[float], p: float) -> float:
    if not vals:
        return 0.0
    s = sorted(vals)
    k = int(round((len(s) - 1) * (p / 100.0)))
    k = max(0, min(len(s) - 1, k))
    return float(s[k])


async def run_once(settings: Settings, *, task_id: str, goal: str) -> dict[str, Any]:
    orch = Orchestrator(settings)
    await orch.init()
    await orch.start()
    t0 = time.perf_counter()
    await orch.submit_task(task_id=task_id, goal=goal, mode="latent")
    await wait_task_graph_complete(orch, task_id, timeout=5.0)
    await wait_until_queue_quiet(orch, timeout=2.0)
    dt = (time.perf_counter() - t0) * 1000.0
    snap = orch.metrics.snapshot()
    await orch.shutdown()
    return {"latency_ms": dt, "metrics": snap}


async def main_async(args: argparse.Namespace) -> dict[str, Any]:
    base = Settings()
    base = replace(
        base,
        llm_enable=False,
        model_effects_enable=False,
        policy_enable=False,
        effects_enable=False,
        distributed_enable=False,
        speculation_enable=bool(args.speculation),
    )
    # Baselines toggles
    base = replace(
        base,
        use_vm=bool(args.use_vm),
        vm_jit_enable=bool(args.jit),
        crp_cache_enabled=not bool(args.no_cache),
        vm_bytecode_cache_enabled=not bool(args.no_cache),
    )

    lat: list[float] = []
    metrics_last: dict[str, Any] = {}
    for i in range(int(args.iters)):
        r = await run_once(base, task_id=f"bench{i}", goal=str(args.goal))
        lat.append(float(r["latency_ms"]))
        metrics_last = dict(r["metrics"] or {})

    out = {
        "bench": "runtime_end_to_end",
        "iters": int(args.iters),
        "latency_ms": {
            "p50": _pct(lat, 50),
            "p95": _pct(lat, 95),
            "avg": statistics.mean(lat) if lat else 0.0,
            "min": min(lat) if lat else 0.0,
            "max": max(lat) if lat else 0.0,
        },
        "config": {
            "use_vm": bool(args.use_vm),
            "jit": bool(args.jit),
            "cache": not bool(args.no_cache),
            "speculation": bool(args.speculation),
        },
        "metrics_last": metrics_last,
    }
    return out


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--iters", type=int, default=25)
    ap.add_argument("--goal", type=str, default="build a fastapi endpoint for health")
    ap.add_argument("--use-vm", action="store_true")
    ap.add_argument("--jit", action="store_true")
    ap.add_argument("--no-cache", action="store_true")
    ap.add_argument("--speculation", action="store_true")
    ap.add_argument("--out", type=str, default="")
    args = ap.parse_args()

    import asyncio

    res = asyncio.run(main_async(args))
    print(json.dumps(res, sort_keys=True, indent=2))
    lat = res["latency_ms"]
    print(f"summary: p50={lat['p50']:.2f}ms p95={lat['p95']:.2f}ms avg={lat['avg']:.2f}ms iters={res['iters']}")
    if args.out:
        p = Path(args.out)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(res, sort_keys=True, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()

