from __future__ import annotations

from latent_comm_platform.crp_bytecode import compile_atoms_to_bytecode
from latent_comm_platform.crp_executor import CRPExecutionEngine, ExecutionContext
from latent_comm_platform.crp_registers import DEFAULT_REGISTER_SCHEMA
from latent_comm_platform.crp_vm import CRPVM, VMRunConfig, VMSandboxLimits
from latent_comm_platform.protocol import CRPAtom, CRPOp
from latent_comm_platform.vm_jit import compile_jit_plan_to_fn
from latent_comm_platform.vm_jit_plan import build_jit_plan


def test_generated_fastpath_equals_vm_for_supported_shape() -> None:
    atoms = [
        CRPAtom(op=CRPOp.ACTION, args={"v": "check"}),
        CRPAtom(op=CRPOp.TARGET, args={"v": "t"}),
        CRPAtom(op=CRPOp.CONSTRAINT, args={"kind": "kv", "v": "y"}),
    ]
    bc = compile_atoms_to_bytecode(atoms)
    eng = CRPExecutionEngine()
    ctx = ExecutionContext(task_id="t", plan_fingerprint="p", extra={})
    vm = CRPVM(engine=eng, limits=VMSandboxLimits(max_instructions=256, timeout_sec=2.0, max_memory_estimate=2_000_000))
    cfg = VMRunConfig(validate_bytecode=True, bytecode_typed_args=True, jit_enabled=False, register_schema=DEFAULT_REGISTER_SCHEMA)
    evm = vm.run(bc, ctx, config=cfg)

    plan = build_jit_plan(bc, DEFAULT_REGISTER_SCHEMA, typed_args=True, typed_args_strict_extra=True)
    fn = compile_jit_plan_to_fn(plan, bytecode=bc, engine=eng)
    assert fn is not None
    ej = fn(ctx)

    assert ej.state_diff.model_dump() == evm.state_diff.model_dump()
    assert ej.outcome == evm.outcome

