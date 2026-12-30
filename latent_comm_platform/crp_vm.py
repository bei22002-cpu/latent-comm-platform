# Copyright (c) 2026 John Beimfohr. All rights reserved.
from __future__ import annotations

import hashlib
import time
from concurrent.futures import ThreadPoolExecutor
from dataclasses import dataclass, field
from typing import Any

from .crp_bytecode import (
    OP_EVAL_DISPATCH,
    BytecodeInstruction,
    BytecodeValidationError,
    bytecode_sha256,
    crp_op_to_id,
    decode_bytecode_instructions,
    instruction_expands_to_atoms,
    prefix_instructions_raw_sha256,
    validate_bytecode,
)
from .crp_registers import (
    DEFAULT_REGISTER_SCHEMA,
    RegisterFileSchema,
    snapshot_registers_array,
    fast_set_core_symbol,
    SLOT_ACTION,
    SLOT_INTENT,
    SLOT_TARGET,
    validate_register_write,
)
from .crp_executor import CRPExecutionEngine, ExecutionContext, ExecutionResult
from .protocol import CRPAtom, CRPPacket, CRPOp, StateDiff
from .trace import trace_event
from .vm_bytecode_cache import VMBytecodeCache, VMPartialState
from .vm_jit import compile_bytecode_to_fn, compile_jit_plan_to_fn
from .vm_profiler import VMProfiler
from .vm_jit_plan import build_jit_plan, jit_plan_fingerprint
from .vm_jit_verify import JITVerifier

_PARALLEL_SAFE_OP_IDS: frozenset[int] = frozenset(
    {
        crp_op_to_id(CRPOp.ENTITY),
        crp_op_to_id(CRPOp.CONSTRAINT),
    }
)


@dataclass
class VMSandboxLimits:
    max_instructions: int = 4096
    timeout_sec: float = 5.0
    max_memory_estimate: int = 2_000_000


@dataclass
class RegisterLayout:
    """
    Maps symbolic register names to array slots.
    Default uses the Phase 8 fixed schema ordering (INTENT, ACTION, TARGET, …).
    """

    names: tuple[str, ...] = tuple(s.name for s in DEFAULT_REGISTER_SCHEMA.registers)
    indices: dict[str, int] = field(init=False)

    def __post_init__(self) -> None:
        object.__setattr__(self, "indices", {n: i for i, n in enumerate(self.names)})


@dataclass
class VMRunConfig:
    register_mode: str = "dict"
    use_typed_registers: bool = False
    bytecode_typed_args: bool = False
    bytecode_typed_args_strict_extra: bool = True
    trace_sample_rate: float = 0.0
    parallel_segments: bool = False
    validate_bytecode: bool = True
    vm_cache: VMBytecodeCache | None = None
    profiler: VMProfiler | None = None
    jit_enabled: bool = False
    vm_cache_schema: str = "1"
    context_signature: str | None = None
    prefix_cache_enabled: bool = True
    register_schema: RegisterFileSchema = field(default_factory=lambda: DEFAULT_REGISTER_SCHEMA)


@dataclass
class CRPVM:
    engine: CRPExecutionEngine = field(default_factory=CRPExecutionEngine)
    limits: VMSandboxLimits = field(default_factory=VMSandboxLimits)
    layout: RegisterLayout = field(default_factory=RegisterLayout)

    registers: dict[str, Any] = field(default_factory=dict)
    _reg_slots: list[Any] = field(default_factory=list)
    stack: list[Any] = field(default_factory=list)
    working_state: dict[str, Any] = field(default_factory=dict)
    ip: int = 0
    instruction_trace: list[dict[str, Any]] = field(default_factory=list)

    def __post_init__(self) -> None:
        if not self._reg_slots:
            self._reg_slots = [None] * len(self.layout.names)

    def reset(self) -> None:
        self.registers.clear()
        self._reg_slots = [None] * max(1, len(self.layout.names))
        self.stack.clear()
        self.working_state.clear()
        self.ip = 0
        self.instruction_trace.clear()

    def _estimate_memory(self, bytecode: bytes, instrs: list[BytecodeInstruction]) -> int:
        n = len(bytecode)
        n += sum(len(str(x)) for x in self.registers.values())
        n += sum(len(str(x)) for x in self.stack)
        n += sum(len(str(ins.args)) for ins in instrs)
        return n

    def _set_register(self, name: str, value: Any, *, mode: str, cfg: VMRunConfig) -> None:
        v = (
            validate_register_write(name, value, schema=cfg.register_schema)
            if cfg.use_typed_registers
            else value
        )
        self.registers[name] = v
        if mode == "array" and name in self.layout.indices:
            idx = self.layout.indices[name]
            while len(self._reg_slots) <= idx:
                self._reg_slots.append(None)
            self._reg_slots[idx] = v

    def compact_register_snapshot(self, cfg: VMRunConfig) -> dict[str, Any]:
        if cfg.register_mode == "array" and cfg.use_typed_registers:
            return snapshot_registers_array(self._reg_slots)
        return {k: v for k, v in sorted(self.registers.items()) if v not in (None, "", 0, 0.0)}

    def _apply_atom_side_effects(self, atom: CRPAtom, *, cfg: VMRunConfig) -> None:
        mode = cfg.register_mode
        if atom.op == CRPOp.ACTION and "v" in atom.args:
            raw = str(atom.args["v"]).upper()
            if (
                mode == "array"
                and cfg.use_typed_registers
                and hasattr(cfg, "register_schema")
                and hasattr(cfg, "bytecode_typed_args")
                and hasattr(cfg, "bytecode_typed_args_strict_extra")
            ):
                # Fast path: skip per-write validation (bytecode already validated; uppercasing deterministic).
                fast_set_core_symbol(self._reg_slots, SLOT_ACTION, raw)
                self.registers["ACTION"] = raw
            else:
                self._set_register("ACTION", raw, mode=mode, cfg=cfg)
        if atom.op == CRPOp.TARGET and "v" in atom.args:
            raw = str(atom.args["v"]).upper()
            if mode == "array" and cfg.use_typed_registers:
                fast_set_core_symbol(self._reg_slots, SLOT_TARGET, raw)
                self.registers["TARGET"] = raw
            else:
                self._set_register("TARGET", raw, mode=mode, cfg=cfg)
        if atom.op == CRPOp.INTENT and "v" in atom.args:
            raw = str(atom.args["v"]).upper()
            if mode == "array" and cfg.use_typed_registers:
                fast_set_core_symbol(self._reg_slots, SLOT_INTENT, raw)
                self.registers["INTENT"] = raw
            else:
                self._set_register("INTENT", raw, mode=mode, cfg=cfg)
        applied = self.working_state.setdefault("atoms_applied", [])
        applied.append({"op": atom.op.value, "args": dict(atom.args), "w": atom.w})

    def _trace_sample_detailed(self, ip: int, bc_hash: str, rate: float) -> bool:
        if rate <= 0:
            return False
        h = int(hashlib.sha256(f"{ip}|{bc_hash}".encode()).hexdigest()[:8], 16)
        return (h % 10_000) < int(rate * 10_000)

    def _parallel_segment_end(self, instrs: list[BytecodeInstruction], start: int) -> int:
        from .crp_bytecode import OP_FUSED_ACTION_TARGET

        j = start
        n = len(instrs)
        while j < n:
            ins = instrs[j]
            if ins.op_id == OP_EVAL_DISPATCH:
                break
            if ins.op_id == OP_FUSED_ACTION_TARGET or ins.op_id not in _PARALLEL_SAFE_OP_IDS:
                break
            j += 1
        return j

    def _expand_segment_parallel(self, segment: list[BytecodeInstruction]) -> list[CRPAtom]:
        if len(segment) < 2:
            return [a for ins in segment for a in instruction_expands_to_atoms(ins)]

        def expand_one(ins: BytecodeInstruction) -> list[CRPAtom]:
            return instruction_expands_to_atoms(ins)

        with ThreadPoolExecutor(max_workers=min(4, len(segment))) as pool:
            chunks = list(pool.map(expand_one, segment))
        out: list[CRPAtom] = []
        for c in chunks:
            out.extend(c)
        return out

    def run(
        self,
        bytecode: bytes,
        ctx: ExecutionContext,
        *,
        trace_settings: Any | None = None,
        register_trace_sample_interval: int = 0,
        config: VMRunConfig | None = None,
    ) -> ExecutionResult:
        cfg = config or VMRunConfig()
        bc_hash = bytecode_sha256(bytecode)
        t_run0 = time.perf_counter()

        # Phase 13: verified JIT fast path (opt-in, deterministic).
        if cfg.jit_enabled and cfg.profiler is not None:
            fn = cfg.profiler.get_jit(bc_hash)
            if fn is not None:
                # Optional shadow verification before trusting.
                if trace_settings is not None and getattr(trace_settings, "vm_jit_verify", False):
                    verifier: JITVerifier = getattr(cfg.profiler, "_jit_verifier", None) or JITVerifier(
                        samples=int(getattr(trace_settings, "vm_jit_verify_samples", 2) or 2)
                    )
                    setattr(cfg.profiler, "_jit_verifier", verifier)
                    if verifier.should_verify(bc_hash) and not cfg.profiler.is_verified(bc_hash):
                        ok, _detail = verifier.verify_once(
                            bytecode_hash=bc_hash,
                            ctx=ctx,
                            jit_fn=fn,
                            vm_fn=compile_bytecode_to_fn(bytecode, self.engine),
                        )
                        if not ok:
                            cfg.profiler.record_mismatch(bc_hash)
                            fn = None
                        else:
                            if not verifier.should_verify(bc_hash):
                                cfg.profiler.mark_verified(bc_hash)
                if fn is not None:
                    cfg.profiler.record_jit_hit(bc_hash)
                    er = fn(ctx)
                    cfg.profiler.record(
                        bc_hash,
                        duration_ms=(time.perf_counter() - t_run0) * 1000.0,
                        instruction_count=0,
                    )
                    return er

        self.reset()
        try:
            if cfg.validate_bytecode:
                instrs = validate_bytecode(
                    bytecode,
                    max_instructions=self.limits.max_instructions,
                    typed_args=cfg.bytecode_typed_args,
                    typed_args_strict_extra=cfg.bytecode_typed_args_strict_extra,
                )
            else:
                instrs = decode_bytecode_instructions(bytecode)
        except (ValueError, BytecodeValidationError) as e:
            return ExecutionResult(
                handled=False,
                outcome={"status": "vm_validation", "reason": str(e)},
                state_diff=StateDiff(added={"executor": {"vm": "invalid_bytecode"}}),
                out_atoms=[CRPAtom(op=CRPOp.FAIL, args={"q": "invalid_bytecode", "k": str(e)[:80]}, w=1.0)],
                need_llm=False,
                handler_key=None,
            )

        if len(instrs) > self.limits.max_instructions:
            return ExecutionResult(
                handled=False,
                outcome={"status": "vm_sandbox", "reason": "too_many_instructions"},
                state_diff=StateDiff(added={"executor": {"vm": "instruction_limit"}}),
                out_atoms=[CRPAtom(op=CRPOp.FAIL, args={"q": "vm_limit", "k": "instructions"}, w=1.0)],
                need_llm=False,
                handler_key=None,
            )

        if cfg.vm_cache is not None:
            fk = cfg.vm_cache.full_key(
                schema_version=cfg.vm_cache_schema,
                bytecode_sha256_hex=bc_hash,
                task_id=ctx.task_id,
                context_signature=cfg.context_signature,
            )
            hit = cfg.vm_cache.get_full(fk)
            if hit is not None:
                return cfg.vm_cache.execution_result_from_full(hit)

        acc_atoms: list[CRPAtom] = []
        start_ip = 0
        if cfg.prefix_cache_enabled and cfg.vm_cache is not None and instrs and instrs[-1].op_id == OP_EVAL_DISPATCH:
            prefix = instrs[:-1]
            if prefix:
                pk = cfg.vm_cache.prefix_key(
                    schema_version=cfg.vm_cache_schema,
                    prefix_raw_sha256=prefix_instructions_raw_sha256(prefix),
                    context_signature=cfg.context_signature,
                )
                pst = cfg.vm_cache.get_prefix(pk)
                if pst is not None:
                    acc_atoms = [
                        CRPAtom(op=CRPOp(d["op"]), args=dict(d["args"]), w=float(d.get("w", 1.0)))
                        for d in pst.acc_atoms_data
                    ]
                    self.registers.update(pst.registers)
                    if cfg.register_mode == "array":
                        for name, val in pst.registers.items():
                            if name in self.layout.indices and val is not None:
                                self._reg_slots[self.layout.indices[name]] = val
                    self.working_state["atoms_applied"] = list(pst.atoms_applied)
                    start_ip = len(prefix)

        deadline = time.perf_counter() + self.limits.timeout_sec

        i = start_ip
        n = len(instrs)
        while i < n:
            if time.perf_counter() > deadline:
                return ExecutionResult(
                    handled=False,
                    outcome={"status": "vm_sandbox", "reason": "timeout"},
                    state_diff=StateDiff(added={"executor": {"vm": "timeout"}}),
                    out_atoms=[CRPAtom(op=CRPOp.FAIL, args={"q": "vm_timeout"}, w=1.0)],
                    need_llm=False,
                    handler_key=None,
                )

            mem_est = self._estimate_memory(bytecode, instrs)
            if mem_est > self.limits.max_memory_estimate:
                return ExecutionResult(
                    handled=False,
                    outcome={"status": "vm_sandbox", "reason": "memory_estimate"},
                    state_diff=StateDiff(added={"executor": {"vm": "memory"}}),
                    out_atoms=[CRPAtom(op=CRPOp.FAIL, args={"q": "vm_memory"}, w=1.0)],
                    need_llm=False,
                    handler_key=None,
                )

            ins = instrs[i]
            self.ip = i

            if ins.op_id == OP_EVAL_DISPATCH:
                pkt = CRPPacket(atoms=list(acc_atoms))
                er = self.engine.execute(pkt, ctx)
                self.instruction_trace.append(
                    {"ip": i, "op_id": ins.op_id, "event": "dispatch", "atom_count": len(acc_atoms)}
                )
                if trace_settings is not None and getattr(trace_settings, "trace_enabled", False):
                    trace_event(
                        trace_settings,
                        "vm_instruction",
                        {
                            "ip": i,
                            "op": "EVAL_DISPATCH",
                            "atom_count": len(acc_atoms),
                            "bytecode_sha256": bc_hash,
                        },
                    )
                self._finalize_run(
                    bytecode=bytecode,
                    bc_hash=bc_hash,
                    cfg=cfg,
                    ctx=ctx,
                    er=er,
                    instrs=instrs,
                    acc_atoms=acc_atoms,
                    t_run0=t_run0,
                    trace_settings=trace_settings,
                )
                return er

            use_parallel = cfg.parallel_segments and i + 1 < n and ins.op_id in _PARALLEL_SAFE_OP_IDS
            j = self._parallel_segment_end(instrs, i) if use_parallel else i + 1
            if use_parallel and j - i >= 2:
                seg = instrs[i:j]
                new_atoms = self._expand_segment_parallel(seg)
                acc_atoms.extend(new_atoms)
                for atom in new_atoms:
                    self._apply_atom_side_effects(atom, cfg=cfg)
                for k in range(i, j):
                    self._trace_instruction(
                        k,
                        instrs[k],
                        trace_settings,
                        bc_hash,
                        cfg,
                        register_trace_sample_interval,
                    )
                i = j
                continue

            atoms_here = instruction_expands_to_atoms(ins)
            for atom in atoms_here:
                acc_atoms.append(atom)
                self._apply_atom_side_effects(atom, cfg=cfg)
            self._trace_instruction(
                i,
                ins,
                trace_settings,
                bc_hash,
                cfg,
                register_trace_sample_interval,
            )
            i += 1

        pkt = CRPPacket(atoms=list(acc_atoms))
        er = self.engine.execute(pkt, ctx)
        self._finalize_run(
            bytecode=bytecode,
            bc_hash=bc_hash,
            cfg=cfg,
            ctx=ctx,
            er=er,
            instrs=instrs,
            acc_atoms=acc_atoms,
            t_run0=t_run0,
            trace_settings=trace_settings,
        )
        return er

    def _trace_instruction(
        self,
        ip: int,
        ins: BytecodeInstruction,
        trace_settings: Any | None,
        bc_hash: str,
        cfg: VMRunConfig,
        register_trace_sample_interval: int,
    ) -> None:
        from .crp_bytecode import OP_FUSED_ACTION_TARGET

        op_label = "FUSED_ACTION_TARGET" if ins.op_id == OP_FUSED_ACTION_TARGET else str(ins.op_id)
        interval_hit = register_trace_sample_interval > 0 and (ip % register_trace_sample_interval == 0)
        sample_hit = self._trace_sample_detailed(ip, bc_hash, cfg.trace_sample_rate)
        detailed = interval_hit or sample_hit
        entry: dict[str, Any] = {"ip": ip, "op_id": ins.op_id, "event": "atom", "op": op_label}
        if detailed:
            entry["registers"] = (
                self.compact_register_snapshot(cfg) if cfg.use_typed_registers else dict(self.registers)
            )
        self.instruction_trace.append(entry)

        if trace_settings is None or not getattr(trace_settings, "trace_enabled", False):
            return
        emit = False
        if cfg.trace_sample_rate <= 0 and register_trace_sample_interval <= 0:
            emit = True
        else:
            emit = detailed
        if emit:
            trace_event(
                trace_settings,
                "vm_instruction",
                {
                    "ip": ip,
                    "op": op_label,
                    "bytecode_sha256": bc_hash,
                    **(
                        {
                            "registers": (
                                self.compact_register_snapshot(cfg)
                                if cfg.use_typed_registers
                                else dict(self.registers)
                            )
                        }
                        if detailed
                        else {}
                    ),
                },
            )

    def _finalize_run(
        self,
        *,
        bytecode: bytes,
        bc_hash: str,
        cfg: VMRunConfig,
        ctx: ExecutionContext,
        er: ExecutionResult,
        instrs: list[BytecodeInstruction],
        acc_atoms: list[CRPAtom],
        t_run0: float,
        trace_settings: Any | None,
    ) -> None:
        elapsed_ms = (time.perf_counter() - t_run0) * 1000.0
        if cfg.profiler is not None:
            cfg.profiler.record(bc_hash, duration_ms=elapsed_ms, instruction_count=len(instrs))
            # Backward compatibility: when JIT is enabled and the program is hot, install at least the
            # decode-once fast path (Phase 5 behavior). Phase 13 "real" JIT is gated separately.
            if (
                cfg.jit_enabled
                and cfg.profiler.is_hot(bc_hash)
                and cfg.profiler.get_jit(bc_hash) is None
                and not getattr(cfg.profiler, "is_blocked", lambda _h: False)(bc_hash)
            ):
                real_enable = bool(trace_settings is not None and getattr(trace_settings, "vm_jit_real_enable", False))
                promote_count = int(getattr(trace_settings, "vm_jit_promotion_count", 8) if trace_settings is not None else 8)
                if real_enable and (cfg.profiler._exec_count.get(bc_hash, 0) >= promote_count):
                    # Build deterministic plan and compile to function; fall back to simple decode+execute if unsupported.
                    try:
                        plan = build_jit_plan(
                            bytecode,
                            cfg.register_schema,
                            typed_args=cfg.bytecode_typed_args,
                            typed_args_strict_extra=cfg.bytecode_typed_args_strict_extra,
                            max_instructions=self.limits.max_instructions,
                        )
                        fp = jit_plan_fingerprint(plan)
                        fn = compile_jit_plan_to_fn(plan, bytecode=bytecode, engine=self.engine) or compile_bytecode_to_fn(
                            bytecode, self.engine
                        )
                        cfg.profiler.store_jit(bc_hash, fn, plan_fingerprint=fp)
                    except Exception:
                        cfg.profiler.store_jit(bc_hash, compile_bytecode_to_fn(bytecode, self.engine))
                else:
                    cfg.profiler.store_jit(bc_hash, compile_bytecode_to_fn(bytecode, self.engine))

        if cfg.vm_cache is None:
            return

        trace_summary = {
            "instruction_steps": len(self.instruction_trace),
            "elapsed_ms": round(elapsed_ms, 4),
        }
        if er.handled:
            fk = cfg.vm_cache.full_key(
                schema_version=cfg.vm_cache_schema,
                bytecode_sha256_hex=bc_hash,
                task_id=ctx.task_id,
                context_signature=cfg.context_signature,
            )
            cfg.vm_cache.put_full(
                fk,
                er=er,
                trace_summary=trace_summary,
                extra_metrics={"bytecode_sha256": bc_hash, "jit_eligible": cfg.jit_enabled},
            )

        if cfg.prefix_cache_enabled and instrs and instrs[-1].op_id == OP_EVAL_DISPATCH:
            prefix = instrs[:-1]
            if prefix:
                pk = cfg.vm_cache.prefix_key(
                    schema_version=cfg.vm_cache_schema,
                    prefix_raw_sha256=prefix_instructions_raw_sha256(prefix),
                    context_signature=cfg.context_signature,
                )
                cfg.vm_cache.put_prefix(
                    pk,
                    VMPartialState(
                        acc_atoms_data=[{"op": a.op.value, "args": a.args, "w": a.w} for a in acc_atoms],
                        registers=dict(self.registers),
                        atoms_applied=list(self.working_state.get("atoms_applied", [])),
                    ),
                )

    @staticmethod
    def _result_fingerprint(er: ExecutionResult) -> str:
        blob = repr(
            (
                er.handled,
                er.need_llm,
                er.handler_key,
                er.outcome,
                er.state_diff.model_dump(),
                [(a.op.value, a.args, a.w) for a in er.out_atoms],
            )
        ).encode("utf-8", errors="replace")
        return hashlib.sha256(blob).hexdigest()


def vm_result_identity_hash(er: ExecutionResult) -> str:
    return CRPVM._result_fingerprint(er)
