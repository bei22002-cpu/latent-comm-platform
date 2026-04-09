from __future__ import annotations

from latent_comm_platform.crp_bytecode import compile_atoms_to_bytecode
from latent_comm_platform.crp_executor import CRPExecutionEngine, ExecutionContext
from latent_comm_platform.crp_vm import CRPVM, VMRunConfig, VMSandboxLimits, vm_result_identity_hash
from latent_comm_platform.protocol import CRPAtom, CRPPacket, CRPOp


def test_vm_replay_deterministic() -> None:
    atoms = [
        CRPAtom(op=CRPOp.ACTION, args={"v": "CREATE"}),
        CRPAtom(op=CRPOp.TARGET, args={"v": "FILE"}),
    ]
    bc = compile_atoms_to_bytecode(atoms)
    ctx = ExecutionContext(task_id="t1", plan_fingerprint="pf", extra={})
    vm = CRPVM()
    h1 = vm_result_identity_hash(vm.run(bc, ctx))
    h2 = vm_result_identity_hash(vm.run(bc, ctx))
    assert h1 == h2


def test_vm_matches_direct_engine() -> None:
    atoms = [
        CRPAtom(op=CRPOp.ACTION, args={"v": "QUERY"}),
        CRPAtom(op=CRPOp.TARGET, args={"v": "ARTIFACT"}),
    ]
    eng = CRPExecutionEngine()
    ctx = ExecutionContext(task_id="t1", plan_fingerprint="pf", extra={})
    er_eng = eng.execute(CRPPacket(atoms=atoms), ctx)
    bc = compile_atoms_to_bytecode(atoms)
    vm = CRPVM(engine=eng)
    er_vm = vm.run(bc, ctx)
    assert er_eng.handled == er_vm.handled
    assert er_eng.handler_key == er_vm.handler_key
    assert er_eng.need_llm == er_vm.need_llm


def test_vm_instruction_limit() -> None:
    atoms = [CRPAtom(op=CRPOp.OK, args={"q": "a"}, w=1.0)] * 50
    bc = compile_atoms_to_bytecode(atoms)
    vm = CRPVM(limits=VMSandboxLimits(max_instructions=3))
    ctx = ExecutionContext(task_id="t1", plan_fingerprint="pf", extra={})
    er = vm.run(bc, ctx, config=VMRunConfig(validate_bytecode=False))
    assert er.handled is False
    assert er.outcome.get("reason") == "too_many_instructions"
