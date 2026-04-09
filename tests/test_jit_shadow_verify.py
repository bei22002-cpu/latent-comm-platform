from __future__ import annotations

from dataclasses import replace

from latent_comm_platform.config import Settings
from latent_comm_platform.crp_bytecode import compile_atoms_to_bytecode, bytecode_sha256
from latent_comm_platform.crp_executor import ExecutionContext
from latent_comm_platform.crp_vm import CRPVM, VMRunConfig, VMSandboxLimits
from latent_comm_platform.protocol import CRPAtom, CRPOp, StateDiff
from latent_comm_platform.vm_profiler import VMProfiler


def test_shadow_verify_mismatch_demotes_deterministically() -> None:
    bc = compile_atoms_to_bytecode([CRPAtom(op=CRPOp.OK, args={"x": "1"})])
    h = bytecode_sha256(bc)
    eng_vm = CRPVM(limits=VMSandboxLimits(max_instructions=128, timeout_sec=2.0, max_memory_estimate=2_000_000))
    prof = VMProfiler(hot_min_executions=1, hot_top_percent=100.0)

    # Store a broken JIT that differs from VM.
    from latent_comm_platform.crp_executor import ExecutionResult

    def bad_fn(_ctx: ExecutionContext) -> ExecutionResult:
        return ExecutionResult(
            handled=False,
            outcome={"status": "bad"},
            state_diff=StateDiff(added={"x": 1}),
            out_atoms=[],
            need_llm=False,
            handler_key=None,
        )

    prof.store_jit(h, bad_fn, plan_fingerprint="fp")
    st = replace(Settings(), vm_jit_verify=True, vm_jit_verify_samples=1)
    cfg = VMRunConfig(jit_enabled=True, profiler=prof, validate_bytecode=True)
    ctx = ExecutionContext(task_id="t", plan_fingerprint="p", extra={})
    _ = eng_vm.run(bc, ctx, trace_settings=st, config=cfg)
    # mismatch should demote
    assert prof.get_jit(h) is None

