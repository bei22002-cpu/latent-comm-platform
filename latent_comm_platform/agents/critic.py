# Copyright (c) 2026 John Beimfohr. All rights reserved.
from __future__ import annotations

from dataclasses import dataclass

from ..protocol import AgentMessage, CRPAtom, CRPPacket, CRPOp, Intent, StateDiff
from .base import Agent


@dataclass
class CriticAgent(Agent):
    """
    Critiques results; attaches routing tier for optional LLM escalation.
    """

    async def handle(self, msg: AgentMessage) -> None:
        if msg.intent != Intent.critique:
            return

        ok = msg.confidence >= 0.35 and msg.crp is not None
        atoms: list[CRPAtom] = []
        if ok:
            atoms.append(CRPAtom(op=CRPOp.OK, args={"q": "basic_checks"}))
        else:
            atoms.append(CRPAtom(op=CRPOp.FAIL, args={"q": "low_confidence"}))

        pkt = CRPPacket(atoms=atoms)
        pkt, budget_meta = self.ctx.budget.enforce(pkt)
        tier = self.ctx.router.tier_for_confidence(msg.confidence)
        decision = {"ok": ok, "confidence": msg.confidence, "notes": "basic_checks", "route_tier": tier}
        await self.ctx.graph_advance(msg.task_id, "critique")
        out = AgentMessage(
            sender=self.agent_id,
            receiver="memory_manager",
            intent=Intent.memory,
            task_id=msg.task_id,
            crp=pkt,
            state_diff=StateDiff(added={"critique": decision}, updated={"critic_budget": budget_meta}),
            confidence=msg.confidence,
            requires_response=False,
            embedding=self.ctx.embedder.encode_structured(pkt.atoms).tolist(),
            meta={
                "mode": msg.meta.get("mode", "latent"),
                "route_tier": tier,
                "need_llm": self.ctx.router.should_invoke_llm(msg.confidence, human_output=False)
                or bool(msg.meta.get("executor_need_llm")),
            },
        )
        await self.ctx.publish(out)
