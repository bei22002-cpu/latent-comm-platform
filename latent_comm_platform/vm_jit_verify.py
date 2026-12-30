# Copyright (c) 2026 John Beimfohr. All rights reserved.
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable

from .crp_executor import ExecutionContext, ExecutionResult


def _norm_er(er: ExecutionResult) -> dict[str, Any]:
    return {
        "handled": bool(er.handled),
        "handler_key": str(er.handler_key) if er.handler_key is not None else None,
        "outcome": dict(er.outcome),
        "state_diff": er.state_diff.model_dump(),
        "out_atoms": [{"op": a.op.value, "args": a.args, "w": a.w} for a in er.out_atoms],
        "need_llm": bool(er.need_llm),
    }


@dataclass
class JITVerifier:
    """
    Shadow-verify generated fast paths: run JIT and VM fallback and compare normalized outputs.
    """

    samples: int = 2
    seen: dict[str, int] = field(default_factory=dict)  # bytecode_hash -> verified samples completed

    def should_verify(self, bytecode_hash: str) -> bool:
        return int(self.seen.get(bytecode_hash, 0)) < int(self.samples)

    def verify_once(
        self,
        *,
        bytecode_hash: str,
        ctx: ExecutionContext,
        jit_fn: Callable[[ExecutionContext], ExecutionResult],
        vm_fn: Callable[[ExecutionContext], ExecutionResult],
    ) -> tuple[bool, str]:
        ej = jit_fn(ctx)
        ev = vm_fn(ctx)
        nj = _norm_er(ej)
        nv = _norm_er(ev)
        if nj != nv:
            return False, "mismatch"
        self.seen[bytecode_hash] = int(self.seen.get(bytecode_hash, 0)) + 1
        return True, ""

