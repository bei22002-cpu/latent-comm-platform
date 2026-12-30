# Copyright (c) 2026 John Beimfohr. All rights reserved.
from __future__ import annotations

from dataclasses import dataclass

from ..protocol import AgentMessage, CRPAtom, CRPPacket, CRPOp, Intent
from .base import Agent


@dataclass
class ParallelWorkerAgent(Agent):
    """
    Deterministic branch worker for parallel DAG segments.
    Completes one branch and forwards fragments to join coordination (orchestrator).
    """

    async def handle(self, msg: AgentMessage) -> None:
        if msg.intent != Intent.execute:
            return
        branch_id = msg.meta.get("dag_node_id", "parallel")
        join_id = msg.meta.get("join_id", "join1")
        plan_fp = (
            msg.crp.fingerprint_stable(intent=Intent.plan, task_id=msg.task_id, state_diff=None) if msg.crp else ""
        )
        fragment = {"branch": branch_id, "plan_fp": plan_fp, "status": "ok"}
        pkt = CRPPacket(atoms=[CRPAtom(op=CRPOp.OK, args={"branch": branch_id})])
        pkt, _ = self.ctx.budget.enforce(pkt)
        if self.ctx.merge_parallel_branch is not None:
            await self.ctx.merge_parallel_branch(
                msg.task_id,
                branch_id=branch_id,
                join_id=join_id,
                fragment=fragment,
                crp=pkt,
            )
