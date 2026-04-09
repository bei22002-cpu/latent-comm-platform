from __future__ import annotations

from latent_comm_platform.crp_bytecode import bytecode_sha256, compile_atoms_to_bytecode
from latent_comm_platform.crp_executor import CRPExecutionEngine, ExecutionContext
from latent_comm_platform.crp_vm import CRPVM, VMRunConfig
from latent_comm_platform.protocol import CRPAtom, CRPOp
from latent_comm_platform.vm_bytecode_cache import VMBytecodeCache
from latent_comm_platform.vm_jit import compile_bytecode_to_fn
from latent_comm_platform.vm_profiler import VMProfiler


def test_jit_fn_matches_vm_after_warmup() -> None:
    atoms = [
        CRPAtom(op=CRPOp.ACTION, args={"v": "CREATE"}),
        CRPAtom(op=CRPOp.TARGET, args={"v": "FILE"}),
    ]
    bc = compile_atoms_to_bytecode(atoms)
    h = bytecode_sha256(bc)
    eng = CRPExecutionEngine()
    ctx = ExecutionContext(task_id="tj", plan_fingerprint="p", extra={})
    prof = VMProfiler(hot_min_executions=2, hot_top_percent=100.0)
    cache = VMBytecodeCache(ttl_sec=60.0, max_entries=32)
    vm = CRPVM(engine=eng)
    cfg = VMRunConfig(
        vm_cache=cache,
        profiler=prof,
        jit_enabled=True,
        vm_cache_schema="t",
        context_signature=None,
    )
    r1 = vm.run(bc, ctx, config=cfg)
    r2 = vm.run(bc, ctx, config=cfg)
    assert prof.is_hot(h)
    fn = prof.get_jit(h)
    assert fn is not None
    r3 = fn(ctx)
    assert r1.outcome == r2.outcome == r3.outcome

    ref = compile_bytecode_to_fn(bc, eng)(ctx)
    assert ref.outcome == r1.outcome


def test_array_register_mode_runs() -> None:
    atoms = [
        CRPAtom(op=CRPOp.ACTION, args={"v": "QUERY"}),
        CRPAtom(op=CRPOp.TARGET, args={"v": "ARTIFACT"}),
    ]
    bc = compile_atoms_to_bytecode(atoms)
    vm = CRPVM()
    ctx = ExecutionContext(task_id="a", plan_fingerprint="p", extra={})
    er = vm.run(bc, ctx, config=VMRunConfig(register_mode="array"))
    assert er.handled
