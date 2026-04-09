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
    orch.publish_audit = []
    await orch.init()
    await orch.start()
    t0 = time.perf_counter()
    await orch.submit_task(task_id=task_id, goal=goal, mode="latent")
    await wait_task_graph_complete(orch, task_id, timeout=8.0)
    await wait_until_queue_quiet(orch, timeout=2.0)
    dt = (time.perf_counter() - t0) * 1000.0
    last = (orch.publish_audit[-1].model_dump() if orch.publish_audit else None)
    await orch.shutdown()
    return {"latency_ms": dt, "final": last, "metrics": orch.metrics.snapshot()}


def main() -> None:
    ap = argparse.ArgumentParser()
    ap.add_argument("--iters", type=int, default=20)
    ap.add_argument("--goal", type=str, default="build a fastapi endpoint for health")
    ap.add_argument("--out", type=str, default="")
    args = ap.parse_args()

    import asyncio

    tmp = Path(".bench_artifacts")
    tmp.mkdir(exist_ok=True)
    eff_log = str(tmp / "effects.log")
    pol_log = str(tmp / "policy.log")

    st_record = replace(
        Settings(),
        llm_enable=False,
        effects_enable=True,
        effect_log_path=eff_log,
        effect_replay_mode="record",
        model_effects_enable=False,
        policy_enable=True,
        policy_log_path=pol_log,
        policy_default_mode="allow",
        policy_enforce_on_replay=True,
        distributed_enable=False,
        speculation_enable=True,
        speculation_max_branches=2,
        speculation_max_concurrent=1,
        speculation_budget_ms=30,
        speculation_branch_prob_threshold=0.0,
    )

    async def run_all() -> dict[str, Any]:
        r1 = await run_once(st_record, task_id="rec0", goal=str(args.goal))
        st_replay = replace(st_record, effect_replay_mode="replay")
        lat: list[float] = []
        for i in range(int(args.iters)):
            rr = await run_once(st_replay, task_id=f"rep{i}", goal=str(args.goal))
            lat.append(float(rr["latency_ms"]))
        return {"record": r1, "lat": lat}

    rr = asyncio.run(run_all())
    r1 = rr["record"]
    lat = rr["lat"]

    out = {
        "bench": "replay_recovery",
        "record_latency_ms": float(r1["latency_ms"]),
        "replay": {
            "iters": int(args.iters),
            "p50_ms": sorted(lat)[len(lat) // 2] if lat else 0.0,
            "p95_ms": sorted(lat)[max(0, int(round((len(lat) - 1) * 0.95)))] if lat else 0.0,
            "avg_ms": statistics.mean(lat) if lat else 0.0,
        },
        "artifacts": {"effect_log_path": eff_log, "policy_log_path": pol_log},
    }
    print(json.dumps(out, sort_keys=True, indent=2))
    print(
        f"summary: record={out['record_latency_ms']:.2f}ms replay_p50={out['replay']['p50_ms']:.2f}ms replay_p95={out['replay']['p95_ms']:.2f}ms"
    )
    if args.out:
        p = Path(args.out)
        p.parent.mkdir(parents=True, exist_ok=True)
        p.write_text(json.dumps(out, sort_keys=True, indent=2), encoding="utf-8")


if __name__ == "__main__":
    main()

