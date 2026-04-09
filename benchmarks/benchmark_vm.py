"""
Run from repo root: python benchmarks/benchmark_vm.py

Compares direct engine.execute vs CRPVM loop vs JIT closure (same semantics).
"""

from __future__ import annotations

import time

from latent_comm_platform.crp_bytecode import compile_atoms_to_bytecode
from latent_comm_platform.crp_executor import CRPExecutionEngine, ExecutionContext
from latent_comm_platform.crp_vm import CRPVM, VMRunConfig
from latent_comm_platform.protocol import CRPAtom, CRPPacket, CRPOp
from latent_comm_platform.vm_jit import compile_bytecode_to_fn


def _bench(label: str, fn, iterations: int = 500) -> float:
    t0 = time.perf_counter()
    for _ in range(iterations):
        fn()
    elapsed = time.perf_counter() - t0
    print(f"{label}: {elapsed * 1000.0:.2f} ms total ({iterations} iters)")
    return elapsed


def main() -> None:
    atoms = [
        CRPAtom(op=CRPOp.ACTION, args={"v": "CREATE"}),
        CRPAtom(op=CRPOp.TARGET, args={"v": "FASTAPI_ENDPOINT"}),
    ]
    pkt = CRPPacket(atoms=atoms)
    bc = compile_atoms_to_bytecode(atoms)
    eng = CRPExecutionEngine()
    ctx = ExecutionContext(task_id="bench", plan_fingerprint="bf", extra={})
    vm = CRPVM(engine=eng)
    jit_fn = compile_bytecode_to_fn(bc, eng)

    n = 800
    _bench("engine.execute(packet)", lambda: eng.execute(pkt, ctx), n)
    _bench(
        "CRPVM.run (no L2 cache)",
        lambda: vm.run(bc, ctx, config=VMRunConfig(vm_cache=None, profiler=None, jit_enabled=False)),
        min(n, 400),
    )
    _bench("compile_bytecode_to_fn(ctx)", lambda: jit_fn(ctx), n)


if __name__ == "__main__":
    main()
