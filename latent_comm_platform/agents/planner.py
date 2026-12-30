# Copyright (c) 2026 John Beimfohr. All rights reserved.
from __future__ import annotations

from dataclasses import dataclass

from ..protocol import AgentMessage, CRPAtom, CRPPacket, CRPOp, Intent, StateDiff
from .base import Agent


@dataclass
class PlannerAgent(Agent):
    """
    Deterministic planner: extends edge-compiled CRP with step atoms; never expands to NL internally.
    """

    async def handle(self, msg: AgentMessage) -> None:
        if msg.intent not in {Intent.plan, Intent.query, Intent.system}:
            return

        base_atoms: list[CRPAtom] = list(msg.crp.atoms) if msg.crp else []
        if not base_atoms:
            g = (msg.text or "").strip() or msg.meta.get("goal", "")
            base_atoms = [CRPAtom(op=CRPOp.GOAL, args={"g": g})] if g else []

        steps = [
            {"id": "s1", "do": "decompose", "obj": "task"},
            {"id": "s2", "do": "execute", "obj": "minimal"},
            {"id": "s3", "do": "critique", "obj": "result"},
            {"id": "s4", "do": "persist", "obj": "outcome"},
        ]
        atoms = list(base_atoms)
        for s in steps:
            atoms.append(CRPAtom(op=CRPOp.STEP, args=s))

        pkt = CRPPacket(atoms=atoms)
        pkt, budget_meta = self.ctx.budget.enforce(pkt)
        plan_fp = pkt.fingerprint_stable(intent=Intent.plan, task_id=msg.task_id, state_diff=None)
        dag = self.ctx.get_dag(msg.task_id)
        receiver = "dag_scheduler" if dag is not None and dag.has_parallel_fanout() else "executor"

        await self.ctx.graph_advance(msg.task_id, "plan")
        out = AgentMessage(
            sender=self.agent_id,
            receiver=receiver,
            intent=Intent.execute,
            task_id=msg.task_id,
            crp=pkt,
            state_diff=StateDiff(
                added={"plan_fp": plan_fp},
                updated={"planner_budget": budget_meta},
            ),
            confidence=min(0.9, msg.confidence + 0.2),
            requires_response=True,
            embedding=self.ctx.embedder.encode_structured(pkt.atoms).tolist(),
            meta={
                "mode": msg.meta.get("mode", "latent"),
                "crp_hints": msg.meta.get("crp_hints"),
            },
        )
        await self.ctx.publish(out)
