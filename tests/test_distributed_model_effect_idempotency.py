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
        return "ACTION|a=ping"


def test_model_effect_replay_dedupes_execution_across_retries(tmp_path: Path) -> None:
    # Simulate "distributed retry" by creating a second orchestrator in replay mode
    # that reads the same effect log and must not re-execute the model call.
    log_path = tmp_path / "effects.log"

    st_record = replace(
        Settings(),
        llm_enable=True,
        effects_enable=True,
        effect_log_path=str(log_path),
        effect_replay_mode="record",
        model_effects_enable=True,
        model_effect_capture_responses=True,
    )
    orch1 = Orchestrator(st_record)
    dm1 = DummyModel()
    orch1.llm_small = dm1

    msg = AgentMessage(
        sender="executor",
        receiver="memory_manager",
        intent=Intent.memory,
        task_id="t1",
        crp=CRPPacket(atoms=[CRPAtom(op=CRPOp.GOAL, args={"g": "x"}, w=1.0)]),
        meta={"need_llm": True, "route_tier": "small", "branch_id": "b1"},
        confidence=0.01,
    )
    _ = asyncio.run(orch1._llm_translate_message(msg))
    assert dm1.calls == 1

    st_replay = replace(
        Settings(),
        llm_enable=True,
        effects_enable=True,
        effect_log_path=str(log_path),
        effect_replay_mode="replay",
        model_effects_enable=True,
        model_effect_capture_responses=True,
        model_effect_allow_reexecute=False,
        model_effect_require_recorded_on_replay=True,
    )
    orch2 = Orchestrator(st_replay)
    dm2 = DummyModel()
    orch2.llm_small = dm2

    out2 = asyncio.run(orch2._llm_translate_message(msg))
    assert dm2.calls == 0
    assert out2.meta.get("llm_translated") is True

