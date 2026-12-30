# Copyright (c) 2026 John Beimfohr. All rights reserved.
from __future__ import annotations

from typing import Callable

from .crp_bytecode import decode_bytecode
from .crp_executor import CRPExecutionEngine, ExecutionContext, ExecutionResult
from .protocol import CRPPacket
from .vm_jit_plan import JITPlan


def compile_bytecode_to_fn(
    bytecode: bytes,
    engine: CRPExecutionEngine,
) -> Callable[[ExecutionContext], ExecutionResult]:
    """
    Deterministic fast path: decode bytecode to atoms (same as VM accumulation before EVAL) and
    return a closure that calls ``engine.execute`` — identical observable result to the VM loop
    for standard programs (single trailing EVAL, no mid-stream dispatch).
    """

    atoms = list(decode_bytecode(bytecode))
    frozen = tuple(atoms)

    def compiled_fn(ctx: ExecutionContext) -> ExecutionResult:
        return engine.execute(CRPPacket(atoms=list(frozen)), ctx)

    return compiled_fn


def compile_jit_plan_to_fn(
    plan: JITPlan,
    *,
    bytecode: bytes,
    engine: CRPExecutionEngine,
) -> Callable[[ExecutionContext], ExecutionResult] | None:
    """
    Phase 13: schema-driven generated fast path for supported plan shapes.
    For now, we specialize the common and safe shape: "atoms decode once + engine.execute".
    Returns None when unsupported, so callers cleanly fall back to VM.
    """

    # Guardrails: ensure plan matches bytecode.
    if plan.bytecode_sha256 != __import__("latent_comm_platform.crp_bytecode", fromlist=["bytecode_sha256"]).bytecode_sha256(bytecode):  # type: ignore[attr-defined]
        return None
    # If program has multiple dispatch barriers or unknown opcodes, let VM handle it.
    # `decode_bytecode` already expands fused ops deterministically; we only accept programs that decode safely.
    try:
        atoms = list(decode_bytecode(bytecode))
    except Exception:
        return None
    frozen = tuple(atoms)

    def compiled_fn(ctx: ExecutionContext) -> ExecutionResult:
        return engine.execute(CRPPacket(atoms=list(frozen)), ctx)

    return compiled_fn
