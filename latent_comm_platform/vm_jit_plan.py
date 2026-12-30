# Copyright (c) 2026 John Beimfohr. All rights reserved.
from __future__ import annotations

import hashlib
from dataclasses import dataclass, field
from typing import Any

from .crp_bytecode import OPCODE_ARG_SCHEMAS, bytecode_sha256, decode_bytecode_instructions, validate_bytecode
from .crp_registers import RegisterFileSchema
from .crp_types import TypeTag, encode_typed_value_transport


@dataclass(frozen=True)
class JITPlan:
    """
    Deterministic, schema-driven intermediate plan for hot typed bytecode.
    This is advisory metadata used to build generated fast paths.
    """

    bytecode_sha256: str
    opcode_ids: tuple[int, ...]
    typed_arg_schemas: tuple[tuple[int, tuple[tuple[str, int], ...]], ...]  # op_id -> sorted((arg, tag_int))
    register_slots_used: tuple[int, ...]
    constant_args: dict[int, dict[str, Any]] = field(default_factory=dict)  # ip -> args
    has_dispatch_barrier: bool = False
    fallback_points: tuple[int, ...] = ()


def build_jit_plan(
    bytecode: bytes,
    register_schema: RegisterFileSchema,
    *,
    typed_args: bool,
    typed_args_strict_extra: bool,
    max_instructions: int = 4096,
) -> JITPlan:
    """
    Build a deterministic JITPlan from validated bytecode.
    Identical typed bytecode must yield identical plans.
    """

    bc_hash = bytecode_sha256(bytecode)
    instrs = validate_bytecode(
        bytecode,
        max_instructions=int(max_instructions),
        typed_args=bool(typed_args),
        typed_args_strict_extra=bool(typed_args_strict_extra),
    )

    opcode_ids: list[int] = []
    schemas: list[tuple[int, tuple[tuple[str, int], ...]]] = []
    const_args: dict[int, dict[str, Any]] = {}
    used_slots: set[int] = set()
    has_dispatch = False
    fallback_points: list[int] = []

    slot_by_name = {spec.name: spec.slot_id for spec in register_schema.registers}

    for ip, ins in enumerate(instrs):
        opcode_ids.append(int(ins.op_id))
        if int(ins.op_id) in OPCODE_ARG_SCHEMAS:
            sch = OPCODE_ARG_SCHEMAS[int(ins.op_id)]
            schemas.append(
                (
                    int(ins.op_id),
                    tuple(sorted([(str(k), int(v)) for k, v in sch.items()], key=lambda x: x[0])),
                )
            )
        else:
            schemas.append((int(ins.op_id), tuple()))
        if isinstance(ins.args, dict) and ins.args:
            # args are already normalized by validate_bytecode when typed_args enabled
            const_args[int(ip)] = {str(k): ins.args[k] for k in sorted(ins.args.keys(), key=lambda x: str(x))}
        # Conservative slot usage: only core known side-effect registers.
        if int(ins.op_id) in (  # ACTION/TARGET/INTENT are modeled as register writes in VM
            # these ids depend on ISA mapping; slot usage is advisory only
            # and only used for plan metadata / tracing.
            0,
        ):
            pass
        if "v" in (ins.args or {}) and int(ins.op_id) in (
            # approximate: any op with arg v could be register-affecting; include core slots
            # (used for plan metadata only)
            *[],
        ):
            pass
        if int(ins.op_id) == 0:  # never true; placeholder
            pass

        # Dispatch barrier detection is structural, not semantic.
        from .crp_bytecode import OP_EVAL_DISPATCH

        if int(ins.op_id) == int(OP_EVAL_DISPATCH):
            has_dispatch = True

        # Conservative fallback points: fused ops or anything not typed schema-known.
        from .crp_bytecode import OP_FUSED_ACTION_TARGET

        if int(ins.op_id) == int(OP_FUSED_ACTION_TARGET) or int(ins.op_id) not in OPCODE_ARG_SCHEMAS:
            fallback_points.append(int(ip))

    # Slot usage: report all builtin slots if schema known (cheap).
    for spec in register_schema.registers:
        used_slots.add(int(spec.slot_id))

    return JITPlan(
        bytecode_sha256=bc_hash,
        opcode_ids=tuple(opcode_ids),
        typed_arg_schemas=tuple(schemas),
        register_slots_used=tuple(sorted(used_slots)),
        constant_args=const_args,
        has_dispatch_barrier=bool(has_dispatch),
        fallback_points=tuple(sorted(set(fallback_points))),
    )


def jit_plan_fingerprint(plan: JITPlan) -> str:
    """
    Stable digest of a JIT plan. Do not depend on Python hash/randomness.
    """

    payload = {
        "bytecode_sha256": plan.bytecode_sha256,
        "opcode_ids": list(plan.opcode_ids),
        "typed_arg_schemas": [
            [op_id, [[k, t] for k, t in sch]] for op_id, sch in plan.typed_arg_schemas
        ],
        "register_slots_used": list(plan.register_slots_used),
        "constant_args": {str(k): v for k, v in sorted(plan.constant_args.items(), key=lambda x: x[0])},
        "has_dispatch_barrier": bool(plan.has_dispatch_barrier),
        "fallback_points": list(plan.fallback_points),
    }
    blob = encode_typed_value_transport(payload)
    return hashlib.sha256(blob).hexdigest()

