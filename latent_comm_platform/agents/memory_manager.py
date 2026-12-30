# Copyright (c) 2026 John Beimfohr. All rights reserved.
from __future__ import annotations

from dataclasses import dataclass

from ..protocol import AgentMessage, Intent
from .base import Agent
from ..capabilities import CapabilityKind, build_capability
from ..policy import PolicyDecision, PolicyEngine


@dataclass
class MemoryManagerAgent(Agent):
    """
    Persists compact outcomes, prunes memory, finalizes task metrics / CRP learning.
    """

    async def handle(self, msg: AgentMessage) -> None:
        if msg.intent != Intent.memory:
            return

        await self.ctx.graph_advance(msg.task_id, "memory")

        # Phase 17: policy enforcement for memory writes (opt-in).
        if getattr(self.ctx.settings, "policy_enable", False):
            pol = PolicyEngine(self.ctx.settings)
            subject = {
                "task_id": msg.task_id,
                "branch_id": str(msg.meta.get("branch_id") or ""),
                "receiver": "memory_manager",
                "runtime_mode": "speculative" if bool(msg.meta.get("speculative")) else "task",
                "distributed_mode": str(getattr(self.ctx.settings, "distributed_mode", "")),
                "replay_mode": str(getattr(self.ctx.settings, "effect_replay_mode", "")),
            }
            cap = build_capability(kind=CapabilityKind.MEMORY_WRITE, target="memory.put", scope=subject)
            d, meta = pol.evaluate_capability(cap, subject=subject)
            if d != PolicyDecision.ALLOW:
                # Deterministic: do not persist if denied/approval required.
                return

        payload = {
            "task_id": msg.task_id,
            "sender": msg.sender,
            "intent": msg.intent.value,
            "crp": msg.crp.model_dump() if msg.crp is not None else None,
            "state_diff": msg.state_diff.model_dump() if msg.state_diff is not None else None,
            "confidence": msg.confidence,
        }
        emb = self.embed_msg(msg)
        await self.ctx.memory.put(
            kind="outcome",
            payload=payload,
            task_id=msg.task_id,
            agent_id=msg.sender,
            importance=min(1.0, 0.5 + msg.confidence * 0.5),
            embedding=emb,
        )

        await self.ctx.memory.prune(
            max_items=int(self.ctx.settings.max_memory_items),
            target_items=int(self.ctx.settings.prune_target_items),
        )

        if self.ctx.finalize_task is not None:
            await self.ctx.finalize_task(msg.task_id, msg)
