# Copyright (c) 2026 John Beimfohr. All rights reserved.
from __future__ import annotations

import hashlib
from enum import Enum
from typing import Any, Literal

from pydantic import BaseModel, Field, model_validator


class Intent(str, Enum):
    plan = "plan"
    execute = "execute"
    critique = "critique"
    query = "query"
    memory = "memory"
    system = "system"


class CRPOp(str, Enum):
    # Compiler / NL-derived (minimal symbolic vocabulary)
    INTENT = "INTENT"
    TARGET = "TARGET"
    ACTION = "ACTION"
    ENTITY = "ENTITY"
    CONSTRAINT = "CONSTRAINT"

    # Core symbolic ops
    GOAL = "GOAL"
    SUBGOAL = "SUBGOAL"
    STEP = "STEP"
    CHECK = "CHECK"
    FAIL = "FAIL"
    OK = "OK"

    # Execution-oriented
    TOOL = "TOOL"
    PATCH = "PATCH"
    RUN = "RUN"

    # Memory-oriented
    MEM_PUT = "MEM_PUT"
    MEM_GET = "MEM_GET"
    MEM_PRUNE = "MEM_PRUNE"


class CRPAtom(BaseModel):
    """
    A compact symbolic unit: opcode + small argument payload.
    Keep args short and structured; avoid natural language.
    """

    op: CRPOp
    args: dict[str, Any] = Field(default_factory=dict)
    w: float = 1.0  # weight/importance


class CRPPacket(BaseModel):
    version: Literal["crp-0.1"] = "crp-0.1"
    atoms: list[CRPAtom] = Field(default_factory=list)

    def fingerprint(self) -> str:
        """Legacy fingerprint (process-dependent). Prefer :meth:`fingerprint_stable`."""

        s = "|".join([a.op.value + ":" + ",".join(sorted(map(str, a.args.keys()))) for a in self.atoms])
        return f"crp:{abs(hash(s)) % (10**12)}"

    def fingerprint_stable(
        self,
        *,
        intent: Intent,
        task_id: str,
        state_diff: StateDiff | None = None,
    ) -> str:
        """
        Deterministic SHA-256 fingerprint (64 hex chars).
        Atoms are order-independent; args JSON-normalized; includes intent, task_id, state_diff.
        """

        from .crp_serialize import fingerprint_payload

        return hashlib.sha256(
            fingerprint_payload(
                version=self.version,
                atoms=self.atoms,
                intent=intent,
                task_id=str(task_id),
                state_diff=state_diff,
            )
        ).hexdigest()


class StateDiff(BaseModel):
    """
    Structured delta updates between agent states.
    Agents should only transmit diffs, never full state.
    Legacy `add` / `remove` accepted on input and normalized to `added` / `removed`.
    """

    added: dict[str, Any] = Field(default_factory=dict)
    updated: dict[str, Any] = Field(default_factory=dict)
    removed: list[str] = Field(default_factory=list)

    @model_validator(mode="before")
    @classmethod
    def _normalize_legacy(cls, data: Any) -> Any:
        if not isinstance(data, dict):
            return data
        out = dict(data)
        if "added" not in out and "add" in out:
            out["added"] = out.pop("add")
        if "removed" not in out and "remove" in out:
            out["removed"] = out.pop("remove", [])
        return out

    @property
    def add(self) -> dict[str, Any]:
        """Backward compatibility: alias for ``added``."""

        return self.added

    @property
    def remove(self) -> list[str]:
        """Backward compatibility: alias for ``removed``."""

        return self.removed


class AgentMessage(BaseModel):
    sender: str
    receiver: str
    intent: Intent
    task_id: str

    # Latent/structured payloads
    crp: CRPPacket | None = None
    state_diff: StateDiff | None = None
    state_vector: list[float] | None = None
    embedding: list[float] | None = None

    # Control
    confidence: float = 0.5
    requires_response: bool = True

    # Edge-only human text (should be empty in latent mode)
    text: str | None = None

    meta: dict[str, Any] = Field(default_factory=dict)

