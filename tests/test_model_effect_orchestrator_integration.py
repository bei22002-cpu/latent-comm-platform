from __future__ import annotations

import asyncio
from dataclasses import replace
from pathlib import Path

from latent_comm_platform.config import Settings
from latent_comm_platform.orchestrator import Orchestrator
from latent_comm_platform.protocol import AgentMessage, CRPAtom, CRPPacket, CRPOp, Intent


class DummyModel:
    def __init__(self) -> None:
        self.available = True
        self.gguf_path = "dummy.gguf"
        self.calls = 0

    def generate(self, prompt: str, *, max_tokens: int = 256, temperature: float = 0.2) -> str:
        self.calls += 1
        # Produce parseable CRP-line output.
        return "ACTION|a=ping"


def test_orchestrator_model_call_effect_log_and_cache(tmp_path: Path) -> None:
    st = replace(
        Settings(),
        llm_enable=True,
        effects_enable=True,
        effect_log_path=str(tmp_path / "effects.log"),
        effect_replay_mode="record",
        model_effects_enable=True,
        model_effect_cache_enable=True,
        model_effect_cache_path=str(tmp_path / "model_cache.sqlite"),
        model_effect_capture_responses=True,
    )
    orch = Orchestrator(st)
    dm = DummyModel()
    orch.llm_small = dm  # force tier->small model

    msg = AgentMessage(
        sender="executor",
        receiver="memory_manager",
        intent=Intent.memory,
        task_id="t1",
        crp=CRPPacket(atoms=[CRPAtom(op=CRPOp.GOAL, args={"g": "x"}, w=1.0)]),
        meta={"need_llm": True, "route_tier": "small", "branch_id": "b1"},
        confidence=0.01,
    )

    out1 = asyncio.run(orch._llm_translate_message(msg))
    assert dm.calls == 1
    assert out1.meta.get("llm_translated") is True

    out2 = asyncio.run(orch._llm_translate_message(msg))
    # Second call should use cache (no extra generate call).
    assert dm.calls == 1
    assert out2.meta.get("llm_translated") is True

    snap = orch.metrics.snapshot()
    assert snap["model_calls_declared"] >= 2
    assert snap["model_calls_cached"] >= 1

