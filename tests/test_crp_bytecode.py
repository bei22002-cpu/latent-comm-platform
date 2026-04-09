from __future__ import annotations

import json

import pytest

from latent_comm_platform.crp_bytecode import (
    OP_EVAL_DISPATCH,
    BytecodeValidationError,
    compile_atoms_to_bytecode,
    compile_atoms_to_bytecode_optimized,
    decode_bytecode,
    decode_bytecode_instructions,
    validate_bytecode,
)
from latent_comm_platform.protocol import CRPAtom, CRPOp


def test_bytecode_roundtrip_identity() -> None:
    atoms = [
        CRPAtom(op=CRPOp.INTENT, args={"v": "EXECUTE"}, w=1.0),
        CRPAtom(op=CRPOp.ACTION, args={"v": "CREATE"}, w=0.9),
        CRPAtom(op=CRPOp.TARGET, args={"v": "FILE"}, w=0.9),
        CRPAtom(op=CRPOp.CONSTRAINT, args={"kind": "NUM", "v": "42"}, w=0.5),
        CRPAtom(op=CRPOp.STEP, args={"id": "s1", "do": "run", "obj": "x"}, w=1.0),
    ]
    bc = compile_atoms_to_bytecode(atoms)
    out = decode_bytecode(bc)
    assert len(out) == len(atoms)
    for a, b in zip(atoms, out):
        assert a.op == b.op
        assert a.args == b.args
        assert abs(a.w - b.w) < 1e-9


def test_bytecode_smaller_than_json_atoms() -> None:
    atoms = [
        CRPAtom(op=CRPOp.STEP, args={"id": f"s{k}", "do": "run", "obj": "task"}, w=1.0)
        for k in range(12)
    ]
    bc = compile_atoms_to_bytecode(atoms)
    j = json.dumps([{"op": a.op.value, "args": a.args, "w": a.w} for a in atoms], separators=(",", ":"))
    assert len(bc) < len(j.encode("utf-8"))


def test_decode_includes_eval_barrier_in_instruction_stream() -> None:
    atoms = [CRPAtom(op=CRPOp.OK, args={"q": "x"}, w=1.0)]
    bc = compile_atoms_to_bytecode(atoms)
    instrs = decode_bytecode_instructions(bc)
    assert instrs[-1].op_id == OP_EVAL_DISPATCH


def test_optimizer_merges_duplicate_constraints() -> None:
    atoms = [
        CRPAtom(op=CRPOp.CONSTRAINT, args={"kind": "NUM", "v": "1"}),
        CRPAtom(op=CRPOp.CONSTRAINT, args={"kind": "NUM", "v": "1"}),
        CRPAtom(op=CRPOp.CONSTRAINT, args={"kind": "NUM", "v": "2"}),
    ]
    raw = compile_atoms_to_bytecode(atoms)
    opt_bc, meta = compile_atoms_to_bytecode_optimized(atoms)
    reduced = (
        meta.get("merged", 0)
        + meta.get("folded", 0)
        + meta.get("dead_removed", 0)
    )
    assert reduced >= 1
    assert len(opt_bc) <= len(raw)


def test_validate_bytecode_rejects_bad_magic() -> None:
    with pytest.raises(BytecodeValidationError):
        validate_bytecode(b"XXXX" + b"\x01" + b"\x00\x00\x00\x00")


def test_fused_action_target_roundtrips_via_optimized_compile() -> None:
    atoms = [
        CRPAtom(op=CRPOp.ACTION, args={"v": "CREATE"}),
        CRPAtom(op=CRPOp.TARGET, args={"v": "FILE"}),
    ]
    bc, meta = compile_atoms_to_bytecode_optimized(atoms)
    assert meta.get("fused", 0) >= 1
    out = decode_bytecode(bc)
    assert len(out) == 2
    assert out[0].op == CRPOp.ACTION and out[1].op == CRPOp.TARGET
