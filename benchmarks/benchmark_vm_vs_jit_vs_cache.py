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


async def _bench_case(label: str, settings: Settings, *, iters: int, goal: str) -> dict[str, Any]:
    lat: list[float] = []
    for i in range(iters):
        orch = Orchestrator(settings)
        await orch.init()
        await orch.start()
        t0 = time.perf_counter()
        tid = f"{label}-{i}"
        await orch.submit_task(task_id=tid, goal=goal, mode="latent")
        await wait_task_graph_complete(orch, tid, timeout=5.0)
        await wait_until_queue_quiet(orch, timeout=2.0)
        await orch.shutdown()
        lat.append((time.perf_counter() - t0) * 1000.0)
    return {
        "label": label,
        "iters": iters,
        "avg_ms": statistics.mean(lat) if lat else 0.0,
        "p50_ms": sorted(lat)[len(lat) // 2] if lat else 0.0,
        "p95_ms": sorted(lat)[max(0, int(round((len(lat) - 1) * 0.95)))] if lat else 0.0,
        "min_ms": min(lat) if lat else 0.0,
        "max_ms": max(lat) if lat else 0.0,
    }


async def main_async(args: argparse.Namespace) -> dict[str, Any]:
    ap = argparse.ArgumentParser()
    ap.add_argument("--iters", type=int, default=15)
    ap.add_argument("--goal", type=str, default="build a fastapi endpoint for health")
    ap.add_argument("--out", type=str, default="")
    base = Settings()
    base = replace(
        base,
        llm_enable=False,
        distributed_enable=False,
        speculation_enable=False,
        effects_enable=False,
        model_effects_enable=False,
        policy_enable=False,
        latent_only=True,
    )

    cases = [
        ("plain_engine", replace(base, use_vm=False, vm_jit_enable=False, crp_cache_enabled=True, vm_bytecode_cache_enabled=True)),
        ("vm_no_jit", replace(base, use_vm=True, vm_jit_enable=False, crp_cache_enabled=True, vm_bytecode_cache_enabled=True)),
        ("vm_with_jit", replace(base, use_vm=True, vm_jit_enable=True, crp_cache_enabled=True, vm_bytecode_cache_enabled=True)),
        ("cache_disabled", replace(base, use_vm=True, vm_jit_enable=True, crp_cache_enabled=False, vm_bytecode_cache_enabled=False)),
    ]

    results = []
    for (lbl, st) in cases:
        results.append(await _bench_case(lbl, st, iters=int(args.iters), goal=str(args.goal)))
    return {"bench": "vm_vs_jit_vs_cache", "cases": results}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--iters", type=int, default=15)
    ap.add_argument("--goal", type=str, default="build a fastapi endpoint for health")
    ap.add_argument("--out", type=str, default="")
    args = ap.parse_args()

    import asyncio

    out = asyncio.run(main_async(args))
    print(json.dumps(out, sort_keys=True, indent=2))
    for r in out["cases"]:
        print(f"{r['label']}: p50={r['p50_ms']:.2f}ms p95={r['p95_ms']:.2f}ms avg={r['avg_ms']:.2f}ms")
    if args.out:
        p = Path(args.out)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(out, sort_keys=True, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()

