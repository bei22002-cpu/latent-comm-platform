# Copyright (c) 2026 John Beimfohr. All rights reserved.
from __future__ import annotations

import hashlib
import struct
from dataclasses import dataclass
from typing import Any

from .crp_types import TypeTag, TypedValueError, normalize_for_tag
from .protocol import CRPAtom, CRPOp

MAGIC = b"CRPB"
FORMAT_VERSION = 1


class BytecodeValidationError(ValueError):
    pass


# Reserved opcode id 0 = EVAL_AND_DISPATCH (synthetic, not in CRPOp enum)
OP_EVAL_DISPATCH = 0
# Extended / fused opcodes (u16); do not collide with CRPOp ids 1..N
OP_FUSED_ACTION_TARGET = 0x8001

# Stable CRPOp → small int (1..N); deterministic across runs
_CRPOP_ORDER: list[CRPOp] = sorted(CRPOp, key=lambda o: o.value)
_CRPOP_TO_ID: dict[CRPOp, int] = {op: idx + 1 for idx, op in enumerate(_CRPOP_ORDER)}
_ID_TO_CRPOP: dict[int, CRPOp] = {idx + 1: op for idx, op in enumerate(_CRPOP_ORDER)}
MAX_CRP_OP_ID = len(_CRPOP_ORDER)

# Optional Phase-8 decode-time arg typing (keys must exist; extra keys rejected when strict)
OPCODE_ARG_SCHEMAS: dict[int, dict[str, TypeTag]] = {}

for _op in CRPOp:
    _oid = _CRPOP_TO_ID[_op]
    if _op in (CRPOp.INTENT, CRPOp.ACTION, CRPOp.TARGET, CRPOp.ENTITY):
        OPCODE_ARG_SCHEMAS[_oid] = {"v": TypeTag.SYMBOL}
    elif _op == CRPOp.CONSTRAINT:
        OPCODE_ARG_SCHEMAS[_oid] = {"kind": TypeTag.SYMBOL, "v": TypeTag.SYMBOL}
    elif _op in (CRPOp.GOAL, CRPOp.SUBGOAL, CRPOp.STEP):
        OPCODE_ARG_SCHEMAS[_oid] = {}  # compiler uses varying small keys (fp, g, …)
    elif _op == CRPOp.CHECK:
        OPCODE_ARG_SCHEMAS[_oid] = {"k": TypeTag.SYMBOL}
    elif _op in (CRPOp.FAIL, CRPOp.OK, CRPOp.TOOL, CRPOp.PATCH, CRPOp.RUN):
        OPCODE_ARG_SCHEMAS[_oid] = {}  # allow any small dict — validated as pass-through below
    elif _op in (CRPOp.MEM_PUT, CRPOp.MEM_GET, CRPOp.MEM_PRUNE):
        OPCODE_ARG_SCHEMAS[_oid] = {}  # keys vary (k, slot, …)


def validate_instruction_args(
    ins: BytecodeInstruction,
    *,
    strict_extra: bool = True,
) -> None:
    """Validate instruction args against :data:`OPCODE_ARG_SCHEMAS` when opcode is a core CRPOp."""

    if ins.op_id == OP_EVAL_DISPATCH:
        if ins.args and strict_extra:
            raise BytecodeValidationError("EVAL_DISPATCH must have empty args")
        return
    if ins.op_id == OP_FUSED_ACTION_TARGET:
        for key in ("av", "tv"):
            if key not in ins.args:
                raise BytecodeValidationError(f"fused op missing {key}")
            normalize_for_tag(str(ins.args[key]), TypeTag.SYMBOL)
        if strict_extra and set(ins.args.keys()) != {"av", "tv"}:
            raise BytecodeValidationError("fused op has extra args")
        return
    schema = OPCODE_ARG_SCHEMAS.get(ins.op_id)
    if schema is None:
        return
    for req in schema:
        if req not in ins.args:
            raise BytecodeValidationError(f"op {ins.op_id} missing arg {req!r}")
    if strict_extra and schema:
        extras = set(ins.args.keys()) - set(schema.keys())
        if extras:
            raise BytecodeValidationError(f"op {ins.op_id} extra args {sorted(extras)}")
    for k, tag in schema.items():
        normalize_for_tag(ins.args[k], tag)


def crp_op_to_id(op: CRPOp) -> int:
    return _CRPOP_TO_ID[op]


def crp_id_to_op(op_id: int) -> CRPOp:
    if op_id == OP_EVAL_DISPATCH:
        raise ValueError("EVAL_DISPATCH is not a CRPOp")
    if op_id >= 0x8000:
        raise ValueError(f"extended opcode {op_id:#x} is not a CRPOp")
    return _ID_TO_CRPOP[op_id]


def is_valid_instruction_op_id(op_id: int) -> bool:
    if op_id == OP_EVAL_DISPATCH or op_id == OP_FUSED_ACTION_TARGET:
        return True
    return 1 <= op_id <= MAX_CRP_OP_ID


def instruction_expands_to_atoms(ins: BytecodeInstruction) -> list[CRPAtom]:
    """Expand one bytecode instruction to zero or more CRP atoms (reversible composition)."""

    if ins.op_id == OP_EVAL_DISPATCH:
        return []
    if ins.op_id == OP_FUSED_ACTION_TARGET:
        av = ins.args.get("av")
        tv = ins.args.get("tv")
        if av is None or tv is None:
            raise ValueError("fused ACTION_TARGET missing av/tv")
        return [
            CRPAtom(op=CRPOp.ACTION, args={"v": str(av)}, w=ins.w),
            CRPAtom(op=CRPOp.TARGET, args={"v": str(tv)}, w=ins.w),
        ]
    return [CRPAtom(op=crp_id_to_op(ins.op_id), args=dict(ins.args), w=ins.w)]


@dataclass(frozen=True)
class BytecodeInstruction:
    """One VM instruction: CRPOp id (or 0 = dispatch barrier) + weight + args."""

    op_id: int
    w: float
    args: dict[str, Any]


def atoms_to_instructions(atoms: list[CRPAtom]) -> list[BytecodeInstruction]:
    out = [
        BytecodeInstruction(op_id=crp_op_to_id(a.op), w=float(a.w), args=dict(a.args)) for a in atoms
    ]
    out.append(BytecodeInstruction(op_id=OP_EVAL_DISPATCH, w=1.0, args={}))
    return out


def instructions_to_atoms(instrs: list[BytecodeInstruction]) -> list[CRPAtom]:
    atoms: list[CRPAtom] = []
    for ins in instrs:
        atoms.extend(instruction_expands_to_atoms(ins))
    return atoms


# --- compact binary value codec (deterministic, smaller than JSON for flat args) ---

_T_NONE = 0
_T_BOOL = 1
_T_INT = 2
_T_FLOAT = 3
_T_STR = 4
_T_DICT = 5
_T_LIST = 6


def _pack_u16(buf: bytearray, n: int) -> None:
    buf.extend(struct.pack("!H", n & 0xFFFF))


def _pack_u32(buf: bytearray, n: int) -> None:
    buf.extend(struct.pack("!I", n & 0xFFFFFFFF))


def _pack_f64(buf: bytearray, x: float) -> None:
    buf.extend(struct.pack("!d", float(x)))


def _pack_str(buf: bytearray, s: str) -> None:
    b = s.encode("utf-8")
    if len(b) > 65535:
        raise ValueError("string too long for bytecode")
    _pack_u16(buf, len(b))
    buf.extend(b)


def _pack_value(buf: bytearray, v: Any) -> None:
    if v is None:
        buf.append(_T_NONE)
    elif isinstance(v, bool):
        buf.append(_T_BOOL)
        buf.append(1 if v else 0)
    elif isinstance(v, int) and not isinstance(v, bool):
        buf.append(_T_INT)
        buf.extend(struct.pack("!q", int(v)))
    elif isinstance(v, float):
        buf.append(_T_FLOAT)
        _pack_f64(buf, v)
    elif isinstance(v, str):
        buf.append(_T_STR)
        _pack_str(buf, v)
    elif isinstance(v, dict):
        buf.append(_T_DICT)
        keys = sorted(v.keys(), key=lambda k: str(k))
        _pack_u16(buf, len(keys))
        for k in keys:
            _pack_str(buf, str(k))
            _pack_value(buf, v[k])
    elif isinstance(v, (list, tuple)):
        buf.append(_T_LIST)
        _pack_u16(buf, len(v))
        for item in v:
            _pack_value(buf, item)
    else:
        raise TypeError(f"unsupported value type for bytecode: {type(v)}")


def _unpack_u16(data: bytes, i: int) -> tuple[int, int]:
    return struct.unpack_from("!H", data, i)[0], i + 2


def _unpack_u32(data: bytes, i: int) -> tuple[int, int]:
    return struct.unpack_from("!I", data, i)[0], i + 4


def _unpack_f64(data: bytes, i: int) -> tuple[float, int]:
    return struct.unpack_from("!d", data, i)[0], i + 8


def _unpack_str(data: bytes, i: int) -> tuple[str, int]:
    ln, i = _unpack_u16(data, i)
    s = data[i : i + ln].decode("utf-8")
    return s, i + ln


def _unpack_value(data: bytes, i: int) -> tuple[Any, int]:
    t = data[i]
    i += 1
    if t == _T_NONE:
        return None, i
    if t == _T_BOOL:
        return data[i] != 0, i + 1
    if t == _T_INT:
        return struct.unpack_from("!q", data, i)[0], i + 8
    if t == _T_FLOAT:
        return _unpack_f64(data, i)
    if t == _T_STR:
        return _unpack_str(data, i)
    if t == _T_DICT:
        n, i = _unpack_u16(data, i)
        d: dict[str, Any] = {}
        for _ in range(n):
            k, i = _unpack_str(data, i)
            d[k], i = _unpack_value(data, i)
        return d, i
    if t == _T_LIST:
        n, i = _unpack_u16(data, i)
        lst: list[Any] = []
        for _ in range(n):
            v, i = _unpack_value(data, i)
            lst.append(v)
        return lst, i
    raise ValueError(f"unknown value type tag {t}")


def _pack_instruction(buf: bytearray, ins: BytecodeInstruction) -> None:
    _pack_u16(buf, ins.op_id & 0xFFFF)
    _pack_f64(buf, ins.w)
    keys = sorted(ins.args.keys(), key=str)
    _pack_u16(buf, len(keys))
    for k in keys:
        _pack_str(buf, str(k))
        _pack_value(buf, ins.args[k])


def _unpack_instruction(data: bytes, i: int) -> tuple[BytecodeInstruction, int]:
    op_id, i = _unpack_u16(data, i)
    w, i = _unpack_f64(data, i)
    nkeys, i = _unpack_u16(data, i)
    args: dict[str, Any] = {}
    for _ in range(nkeys):
        k, i = _unpack_str(data, i)
        v, i = _unpack_value(data, i)
        args[k] = v
    return BytecodeInstruction(op_id=op_id, w=w, args=args), i


def compile_atoms_to_bytecode(atoms: list[CRPAtom]) -> bytes:
    """
    Deterministic, compact bytecode: CRPOp ids + f64 weight + sorted-key arg blobs.
    Appends synthetic OP_EVAL_DISPATCH (id 0) so the VM knows when to run handler dispatch.
    """

    instrs = atoms_to_instructions(atoms)
    buf = bytearray()
    buf.extend(MAGIC)
    buf.append(FORMAT_VERSION)
    _pack_u32(buf, len(instrs))
    for ins in instrs:
        _pack_instruction(buf, ins)
    return bytes(buf)


def decode_bytecode(bytecode: bytes) -> list[CRPAtom]:
    """Reverse :func:`compile_atoms_to_bytecode`; drops internal EVAL/DISPATCH marker."""

    if len(bytecode) < 5 + 1 + 4:
        raise ValueError("bytecode too short")
    if bytecode[:4] != MAGIC:
        raise ValueError("invalid bytecode magic")
    if bytecode[4] != FORMAT_VERSION:
        raise ValueError("unsupported bytecode version")
    i = 5
    n, i = _unpack_u32(bytecode, i)
    instrs: list[BytecodeInstruction] = []
    for _ in range(n):
        ins, i = _unpack_instruction(bytecode, i)
        instrs.append(ins)
    if i != len(bytecode):
        raise ValueError("trailing bytecode garbage")
    return instructions_to_atoms(instrs)


def bytecode_sha256(bytecode: bytes) -> str:
    return hashlib.sha256(bytecode).hexdigest()


def pack_instructions_raw(instrs: list[BytecodeInstruction]) -> bytes:
    """Serialize instruction list (no file header) for prefix hashing."""

    buf = bytearray()
    _pack_u32(buf, len(instrs))
    for ins in instrs:
        _pack_instruction(buf, ins)
    return bytes(buf)


def prefix_instructions_raw_sha256(instrs: list[BytecodeInstruction]) -> str:
    return hashlib.sha256(pack_instructions_raw(instrs)).hexdigest()


def validate_bytecode(
    bytecode: bytes,
    *,
    max_instructions: int = 4096,
    typed_args: bool = False,
    typed_args_strict_extra: bool = True,
) -> list[BytecodeInstruction]:
    """
    Verify magic, version, opcode ids, and instruction count before execution.
    Returns decoded instructions on success.
    """

    try:
        instrs = decode_bytecode_instructions(bytecode)
    except ValueError as e:
        raise BytecodeValidationError(str(e)) from e
    if len(instrs) > max_instructions:
        raise BytecodeValidationError(f"too many instructions: {len(instrs)} > {max_instructions}")
    for idx, ins in enumerate(instrs):
        if not is_valid_instruction_op_id(ins.op_id):
            raise BytecodeValidationError(f"invalid op_id {ins.op_id} at index {idx}")
        if ins.op_id == OP_FUSED_ACTION_TARGET:
            if "av" not in ins.args or "tv" not in ins.args:
                raise BytecodeValidationError("fused instruction missing av/tv")
        if typed_args:
            try:
                validate_instruction_args(ins, strict_extra=typed_args_strict_extra)
            except TypedValueError as e:
                raise BytecodeValidationError(str(e)) from e
    return instrs


def decode_bytecode_instructions(bytecode: bytes) -> list[BytecodeInstruction]:
    """Full instruction stream including trailing EVAL/DISPATCH (op_id 0)."""

    if len(bytecode) < 5 + 1 + 4:
        raise ValueError("bytecode too short")
    if bytecode[:4] != MAGIC:
        raise ValueError("invalid bytecode magic")
    if bytecode[4] != FORMAT_VERSION:
        raise ValueError("unsupported bytecode version")
    i = 5
    n, i = _unpack_u32(bytecode, i)
    instrs: list[BytecodeInstruction] = []
    for _ in range(n):
        ins, i = _unpack_instruction(bytecode, i)
        instrs.append(ins)
    if i != len(bytecode):
        raise ValueError("trailing bytecode garbage")
    return instrs


def fuse_action_target_pass(
    body: list[BytecodeInstruction],
    meta: dict[str, Any],
) -> list[BytecodeInstruction]:
    """Fuse adjacent ACTION(v) + TARGET(v) into one extended instruction."""

    out: list[BytecodeInstruction] = []
    i = 0
    aid = crp_op_to_id(CRPOp.ACTION)
    tid = crp_op_to_id(CRPOp.TARGET)
    while i < len(body):
        if (
            i + 1 < len(body)
            and body[i].op_id == aid
            and body[i + 1].op_id == tid
            and "v" in body[i].args
            and "v" in body[i + 1].args
        ):
            w = max(float(body[i].w), float(body[i + 1].w))
            out.append(
                BytecodeInstruction(
                    op_id=OP_FUSED_ACTION_TARGET,
                    w=w,
                    args={"av": str(body[i].args["v"]), "tv": str(body[i + 1].args["v"])},
                )
            )
            meta["fused"] = meta.get("fused", 0) + 1
            i += 2
        else:
            out.append(body[i])
            i += 1
    return out


def optimize_bytecode_instructions(
    instrs: list[BytecodeInstruction],
    *,
    fuse_action_target: bool = True,
) -> tuple[list[BytecodeInstruction], dict[str, Any]]:
    """
    Compiler-style passes on the instruction list (before re-serializing).
    Preserves trailing EVAL if present; returns metadata about passes applied.
    """

    meta: dict[str, Any] = {"dead_removed": 0, "merged": 0, "folded": 0}
    if not instrs:
        return instrs, meta

    eval_tail: list[BytecodeInstruction] = []
    body = instrs
    if body and body[-1].op_id == OP_EVAL_DISPATCH:
        eval_tail = [body[-1]]
        body = body[:-1]

    # Pass 1: adjacent duplicate elimination (same op, args, w)
    deduped: list[BytecodeInstruction] = []
    for ins in body:
        if deduped and _instruction_eq(deduped[-1], ins):
            meta["dead_removed"] += 1
            continue
        deduped.append(ins)

    # Pass 2: merge adjacent identical CONSTRAINT (kind+v) — keep last
    merged = _fold_constraint_run(deduped, meta)

    # Pass 3: constant folding — consecutive CONSTRAINT NUM with same v → one
    folded = _fold_constraint_constants(merged, meta)

    fused_body = fuse_action_target_pass(folded, meta) if fuse_action_target else folded

    return fused_body + eval_tail, meta


def _instruction_eq(a: BytecodeInstruction, b: BytecodeInstruction) -> bool:
    return a.op_id == b.op_id and abs(a.w - b.w) < 1e-12 and a.args == b.args


def _fold_constraint_run(
    body: list[BytecodeInstruction],
    meta: dict[str, Any],
) -> list[BytecodeInstruction]:
    out: list[BytecodeInstruction] = []
    i = 0
    while i < len(body):
        cur = body[i]
        if cur.op_id == crp_op_to_id(CRPOp.CONSTRAINT):
            j = i + 1
            last = cur
            while j < len(body) and body[j].op_id == crp_op_to_id(CRPOp.CONSTRAINT):
                if body[j].args != cur.args:
                    break
                meta["merged"] += 1
                last = body[j]
                j += 1
            out.append(last)
            i = j
        else:
            out.append(cur)
            i += 1
    return out


def _fold_constraint_constants(
    body: list[BytecodeInstruction],
    meta: dict[str, Any],
) -> list[BytecodeInstruction]:
    out: list[BytecodeInstruction] = []
    prev: BytecodeInstruction | None = None
    for ins in body:
        if (
            prev is not None
            and prev.op_id == crp_op_to_id(CRPOp.CONSTRAINT)
            and ins.op_id == crp_op_to_id(CRPOp.CONSTRAINT)
            and prev.args.get("kind") == "NUM"
            and ins.args.get("kind") == "NUM"
            and prev.args.get("v") == ins.args.get("v")
        ):
            meta["folded"] += 1
            continue
        out.append(ins)
        prev = ins
    return out


def compile_atoms_to_bytecode_optimized(atoms: list[CRPAtom]) -> tuple[bytes, dict[str, Any]]:
    """Compile with VM optimization passes applied to the instruction stream."""

    instrs = atoms_to_instructions(atoms)
    opt, meta = optimize_bytecode_instructions(instrs)
    buf = bytearray()
    buf.extend(MAGIC)
    buf.append(FORMAT_VERSION)
    _pack_u32(buf, len(opt))
    for ins in opt:
        _pack_instruction(buf, ins)
    return bytes(buf), meta
