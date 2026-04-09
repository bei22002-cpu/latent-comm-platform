from __future__ import annotations

import asyncio
from dataclasses import replace
from pathlib import Path

from latent_comm_platform.config import Settings
from latent_comm_platform.orchestrator import Orchestrator
from latent_comm_platform.policy import PolicyDecision, PolicyRule
from latent_comm_platform.capabilities import CapabilityKind
from latent_comm_platform.protocol import AgentMessage, CRPAtom, CRPPacket, CRPOp, Intent


class DummyModel:
    def __init__(self) -> None:
        self.available = True
        self.gguf_path = "dummy.gguf"
        self.calls = 0

    def generate(self, prompt: str, *, max_tokens: int = 256, temperature: float = 0.2) -> str:
        self.calls += 1
        return "ACTION|a=ping"


def test_policy_requires_approval_blocks_model_call(tmp_path: Path) -> None:
    st = replace(
        Settings(),
        llm_enable=True,
        policy_enable=True,
        policy_default_mode="allow",
        policy_log_path=str(tmp_path / "policy.log"),
        approvals_enable=False,
    )
    orch = Orchestrator(st)
    # Force policy rule: require approval for model calls
    from latent_comm_platform.policy import PolicyEngine

    pe = PolicyEngine(
        st,
        rules=[
            PolicyRule(
                rule_id="req_model",
                kinds={CapabilityKind.MODEL_CALL},
                target_prefix=None,
                subject_constraints={},
                decision=PolicyDecision.REQUIRE_APPROVAL,
                priority=100,
            )
        ],
        log_path=Path(st.policy_log_path),
    )
    # Monkeypatch engine on orchestrator (supported cache field).
    orch._policy_engine = pe
    dm = DummyModel()
    orch.llm_small = dm

    msg = AgentMessage(
        sender="executor",
        receiver="memory_manager",
        intent=Intent.memory,
        task_id="t1",
        crp=CRPPacket(atoms=[CRPAtom(op=CRPOp.GOAL, args={"g": "x"}, w=1.0)]),
        meta={"need_llm": True, "route_tier": "small", "branch_id": "b1"},
        confidence=0.01,
    )

    out = asyncio.run(orch._llm_translate_message(msg))
    assert dm.calls == 0
    assert out.meta.get("llm_translate") == "approval_required"
    assert out.meta.get("approval_id")

