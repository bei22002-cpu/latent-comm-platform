from __future__ import annotations

from latent_comm_platform.crp_bytecode import bytecode_sha256, compile_atoms_to_bytecode
from latent_comm_platform.distributed.work_unit import WorkUnit, decode_work_unit_binary, encode_work_unit_binary
from latent_comm_platform.protocol import CRPAtom, CRPOp


def test_work_unit_binary_roundtrip() -> None:
    bc = compile_atoms_to_bytecode([CRPAtom(op=CRPOp.OK, args={"x": "1"})])
    wu = WorkUnit(
        task_id="t",
        node_id="n",
        bytecode_sha256=bytecode_sha256(bc),
        bytecode=bc,
        schema_version="1",
        context_signature="ctx",
        execution_mode="vm",
        sandbox={"max_instructions": 64, "timeout_sec": 1.0, "max_memory_estimate": 2_000_000},
        retry_count=1,
        parent={"plan_fp": "abcd"},
        correlation_id="c" * 32,
    )
    blob = encode_work_unit_binary(wu)
    wu2 = decode_work_unit_binary(blob)
    assert wu2.to_transport_payload() == wu.to_transport_payload()

