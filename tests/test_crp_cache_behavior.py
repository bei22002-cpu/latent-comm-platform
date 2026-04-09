from __future__ import annotations

from dataclasses import replace
from pathlib import Path

from latent_comm_platform.config import Settings
from latent_comm_platform.crp_cache import CRPCache
from latent_comm_platform.crp_exec_cache import execution_cache_fingerprint
from latent_comm_platform.crp_executor import CRPExecutionEngine, ExecutionContext
from latent_comm_platform.protocol import CRPAtom, CRPPacket, CRPOp, Intent


def test_cache_miss_then_hit_identical_state_diff(tmp_path: Path) -> None:
    settings = replace(Settings(), crp_exec_cache_schema="1", db_path=tmp_path / "x.sqlite3")
    cache = CRPCache(ttl_sec=60.0, max_entries=50)
    engine = CRPExecutionEngine()
    pkt = CRPPacket(
        atoms=[
            CRPAtom(op=CRPOp.ACTION, args={"v": "CREATE"}),
            CRPAtom(op=CRPOp.TARGET, args={"v": "FASTAPI_ENDPOINT"}),
        ]
    )
    tid = "t_cache"
    key = execution_cache_fingerprint(
        schema_version=settings.crp_exec_cache_schema,
        pkt=pkt,
        intent=Intent.execute,
        task_id=tid,
        state_diff=None,
    )
    assert cache.get(key) is None
    ctx = ExecutionContext(task_id=tid, plan_fingerprint="pf", extra={})
    er = engine.execute(pkt, ctx)
    assert er.handled
    cache.put(
        key,
        outcome=dict(er.outcome),
        state_diff_data=er.state_diff.model_dump(),
        out_atoms_data=[{"op": a.op.value, "args": a.args, "w": a.w} for a in er.out_atoms],
        metrics={"handler": er.handler_key},
    )
    hit = cache.get(key)
    assert hit is not None
    assert hit.state_diff_data == er.state_diff.model_dump()
    st = cache.stats()
    assert st["hit_count"] >= 1


def test_execution_cache_schema_bumps_key() -> None:
    s = replace(Settings(), crp_exec_cache_schema="1")
    s2 = replace(Settings(), crp_exec_cache_schema="2")
    pkt = CRPPacket(atoms=[CRPAtom(op=CRPOp.OK, args={"q": "x"}, w=1.0)])
    k1 = execution_cache_fingerprint(
        schema_version=s.crp_exec_cache_schema,
        pkt=pkt,
        intent=Intent.execute,
        task_id="t",
        state_diff=None,
    )
    k2 = execution_cache_fingerprint(
        schema_version=s2.crp_exec_cache_schema,
        pkt=pkt,
        intent=Intent.execute,
        task_id="t",
        state_diff=None,
    )
    assert k1 != k2
