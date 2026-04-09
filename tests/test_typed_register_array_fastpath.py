from __future__ import annotations

from dataclasses import replace

from latent_comm_platform.config import Settings
from latent_comm_platform.crp_bytecode import compile_atoms_to_bytecode
from latent_comm_platform.crp_executor import ExecutionContext
from latent_comm_platform.crp_vm import CRPVM, VMRunConfig, VMSandboxLimits
from latent_comm_platform.protocol import CRPAtom, CRPOp


def test_typed_array_register_fastpath_equals_default_behavior() -> None:
    bc = compile_atoms_to_bytecode(
        [
            CRPAtom(op=CRPOp.INTENT, args={"v": "plan"}),
            CRPAtom(op=CRPOp.ACTION, args={"v": "ok"}),
            CRPAtom(op=CRPOp.TARGET, args={"v": "x"}),
        ]
    )
    ctx = ExecutionContext(task_id="t", plan_fingerprint="p", extra={})
    vm = CRPVM(limits=VMSandboxLimits(max_instructions=128, timeout_sec=2.0, max_memory_estimate=2_000_000))
    base = vm.run(bc, ctx, config=VMRunConfig(register_mode="array", use_typed_registers=True, validate_bytecode=True))

    st = replace(Settings(), vm_typed_register_fastpath=True)
    fast = vm.run(
        bc,
        ctx,
        trace_settings=st,
        config=VMRunConfig(register_mode="array", use_typed_registers=True, validate_bytecode=True),
    )
    assert fast.state_diff.model_dump() == base.state_diff.model_dump()
    assert fast.outcome == base.outcome

