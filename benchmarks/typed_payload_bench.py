"""
Compare JSON canonical work-unit size vs typed compact encoding (Phase 8).

Run: python -m benchmarks.typed_payload_bench
"""

from __future__ import annotations

import json
import time

from latent_comm_platform.crp_bytecode import bytecode_sha256, compile_atoms_to_bytecode
from latent_comm_platform.distributed.work_unit import CURRENT_WORK_UNIT_BUNDLE, WorkUnit
from latent_comm_platform.distributed.work_unit import work_unit_payload_compact_typed
from latent_comm_platform.protocol import CRPAtom, CRPOp


def main() -> None:
    bc = compile_atoms_to_bytecode(
        [
            CRPAtom(op=CRPOp.ACTION, args={"v": "run"}),
            CRPAtom(op=CRPOp.TARGET, args={"v": "api"}),
        ]
    )
    h = bytecode_sha256(bc)
    wu = WorkUnit(
        task_id="bench",
        node_id="n1",
        bytecode_sha256=h,
        bytecode=bc,
        schema_version="1",
        context_signature="ctxsig",
        execution_mode="vm",
        sandbox={"max_instructions": 64, "timeout_sec": 5.0, "max_memory_estimate": 1000},
        retry_count=0,
        parent={"plan_fp": "fp"},
        register_schema_version=CURRENT_WORK_UNIT_BUNDLE["register_schema_version"],
        state_schema_version=CURRENT_WORK_UNIT_BUNDLE["state_schema_version"],
        bytecode_schema_version=CURRENT_WORK_UNIT_BUNDLE["bytecode_schema_version"],
        work_unit_schema_version=CURRENT_WORK_UNIT_BUNDLE["work_unit_schema_version"],
    )
    json_blob = wu.to_bytes()
    typed_blob = work_unit_payload_compact_typed(wu)

    t0 = time.perf_counter()
    for _ in range(2000):
        _ = json.loads(wu.to_bytes().decode("utf-8"))
    t_json = time.perf_counter() - t0

    from latent_comm_platform.crp_types import decode_typed_value

    t1 = time.perf_counter()
    for _ in range(2000):
        _, _end = decode_typed_value(typed_blob, 0)
        assert _end == len(typed_blob)
    t_typed = time.perf_counter() - t1

    ratio = len(json_blob) / max(len(typed_blob), 1)
    print("work_unit JSON bytes:", len(json_blob))
    print("work_unit typed bytes:", len(typed_blob))
    print("size ratio (JSON / typed):", round(ratio, 3))
    print("decode 2000x JSON ms:", round(t_json * 1000, 2))
    print("decode 2000x typed ms:", round(t_typed * 1000, 2))


if __name__ == "__main__":
    main()
