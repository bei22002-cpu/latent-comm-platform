from __future__ import annotations

from latent_comm_platform.crp_bytecode import compile_atoms_to_bytecode
from latent_comm_platform.crp_vm import CRPVM, VMRunConfig, VMSandboxLimits
from latent_comm_platform.crp_executor import ExecutionContext
from latent_comm_platform.protocol import CRPAtom, CRPOp


def test_array_typed_registers_match_dict_mode_outcome() -> None:
    atoms = [
        CRPAtom(op=CRPOp.INTENT, args={"v": "plan"}),
        CRPAtom(op=CRPOp.ACTION, args={"v": "patch"}),
        CRPAtom(op=CRPOp.TARGET, args={"v": "db"}),
    ]
    bc = compile_atoms_to_bytecode(atoms)
    limits = VMSandboxLimits(max_instructions=64, timeout_sec=10.0, max_memory_estimate=1_000_000)
    ctx = ExecutionContext(task_id="t", plan_fingerprint="fp")

    cfg_dict = VMRunConfig(register_mode="dict", use_typed_registers=False, validate_bytecode=True)
    vm1 = CRPVM(limits=limits)
    er1 = vm1.run(bc, ctx, config=cfg_dict)

    cfg_arr = VMRunConfig(
        register_mode="array",
        use_typed_registers=True,
        validate_bytecode=True,
        bytecode_typed_args=False,
    )
    vm2 = CRPVM(limits=limits)
    er2 = vm2.run(bc, ctx, config=cfg_arr)

    assert er1.handled == er2.handled
    assert er1.outcome == er2.outcome
    assert vm2.registers.get("ACTION") == vm1.registers.get("ACTION")
    assert vm2._reg_slots[1] == vm2.registers.get("ACTION")
