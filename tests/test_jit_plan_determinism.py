from __future__ import annotations

from latent_comm_platform.crp_bytecode import compile_atoms_to_bytecode
from latent_comm_platform.crp_registers import DEFAULT_REGISTER_SCHEMA
from latent_comm_platform.protocol import CRPAtom, CRPOp
from latent_comm_platform.vm_jit_plan import build_jit_plan, jit_plan_fingerprint


def test_same_typed_bytecode_yields_same_plan_fingerprint() -> None:
    bc = compile_atoms_to_bytecode(
        [
            CRPAtom(op=CRPOp.ACTION, args={"v": "do"}),
            CRPAtom(op=CRPOp.TARGET, args={"v": "x"}),
            CRPAtom(op=CRPOp.CONSTRAINT, args={"kind": "kv", "v": "b"}),
        ]
    )
    p1 = build_jit_plan(bc, DEFAULT_REGISTER_SCHEMA, typed_args=True, typed_args_strict_extra=True)
    p2 = build_jit_plan(bc, DEFAULT_REGISTER_SCHEMA, typed_args=True, typed_args_strict_extra=True)
    assert jit_plan_fingerprint(p1) == jit_plan_fingerprint(p2)

