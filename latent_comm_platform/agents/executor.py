# Copyright (c) 2026 John Beimfohr. All rights reserved.
from __future__ import annotations

from dataclasses import dataclass

from ..crp_exec_cache import (
    execution_cache_fingerprint,
    execution_cache_fingerprint_vm,
    execution_context_signature,
)
from ..crp_executor import CRPExecutionEngine, ExecutionContext
from ..crp_optimizer import optimize_crp_atoms
from ..crp_vm import CRPVM, VMRunConfig, VMSandboxLimits
from ..protocol import AgentMessage, CRPAtom, CRPPacket, CRPOp, Intent, StateDiff
from ..trace import trace_event
from .base import Agent


@dataclass
class ExecutorAgent(Agent):
    """CRP-native executor: optimize → learning rewrite → cache → VM or engine → publish."""

    async def handle(self, msg: AgentMessage) -> None:
        if msg.intent != Intent.execute or msg.crp is None:
            return

        plan_fp = msg.crp.fingerprint_stable(intent=Intent.plan, task_id=msg.task_id, state_diff=None)
        trace_event(
            self.ctx.settings,
            "crp_before_optimize",
            {
                "task_id": msg.task_id,
                "atom_count": len(msg.crp.atoms),
                "ops": [a.op.value for a in msg.crp.atoms],
            },
        )
        atoms, om = optimize_crp_atoms(list(msg.crp.atoms))
        pkt_work = CRPPacket(atoms=atoms)
        trace_event(
            self.ctx.settings,
            "crp_after_optimize",
            {
                "task_id": msg.task_id,
                "atom_count": len(pkt_work.atoms),
                "ops": [a.op.value for a in pkt_work.atoms],
                "optimizer": om,
            },
        )

        if self.ctx.settings.crp_learning_rewrite and self.ctx.suggest_crp_rewrite is not None:
            alt = await self.ctx.suggest_crp_rewrite(pkt_work)
            if alt is not None and len(alt.atoms) < len(pkt_work.atoms):
                pkt_work = alt
                om = {**om, "learning_rewrite": True}

        if self.ctx.settings.strict_symbolic_mode:
            from ..crp_isa import validate_packet_atoms

            pkt_work = CRPPacket(
                atoms=validate_packet_atoms(
                    pkt_work.atoms,
                    strict_symbolic_mode=True,
                    normalize=True,
                )
            )
        elif self.ctx.settings.crp_validate_isa:
            from ..crp_isa import validate_packet_atoms

            pkt_work = CRPPacket(
                atoms=validate_packet_atoms(
                    pkt_work.atoms,
                    strict_symbolic_mode=False,
                    normalize=True,
                )
            )

        ex_ctx = ExecutionContext(task_id=msg.task_id, plan_fingerprint=plan_fp, extra=dict(msg.meta))

        engine: CRPExecutionEngine | None = self.ctx.crp_engine
        cache = self.ctx.crp_cache
        meta_base: dict = {"optimizer": om, "mode": msg.meta.get("mode", "latent")}

        bytecode: bytes | None = None
        if self.ctx.settings.use_vm:
            from ..crp_bytecode import bytecode_sha256, compile_atoms_to_bytecode_optimized

            bytecode, vm_opt_meta = compile_atoms_to_bytecode_optimized(list(pkt_work.atoms))
            bc_hash = bytecode_sha256(bytecode)
            ctx_sig = (
                execution_context_signature(ex_ctx)
                if self.ctx.settings.vm_cache_include_context
                else None
            )
            cache_key = execution_cache_fingerprint_vm(
                schema_version=self.ctx.settings.crp_exec_cache_schema,
                bytecode_sha256_hex=bc_hash,
                task_id=msg.task_id,
                context_signature=ctx_sig,
            )
            meta_base = {
                **meta_base,
                "vm": True,
                "bytecode_sha256": bc_hash,
                "vm_optimizer": vm_opt_meta,
            }
            trace_event(
                self.ctx.settings,
                "crp_bytecode",
                {"task_id": msg.task_id, "bytecode_bytes": len(bytecode), "sha256": bc_hash},
            )
        else:
            cache_key = execution_cache_fingerprint(
                schema_version=self.ctx.settings.crp_exec_cache_schema,
                pkt=pkt_work,
                intent=Intent.execute,
                task_id=msg.task_id,
                state_diff=None,
            )

        if cache is not None:
            hit = cache.get(cache_key)
            trace_event(
                self.ctx.settings,
                "crp_cache_lookup",
                {"task_id": msg.task_id, "hit": hit is not None, "key_prefix": cache_key[:24]},
            )
            if hit is not None:
                out_atoms = [
                    CRPAtom(op=CRPOp(d["op"]), args=dict(d["args"]), w=float(d.get("w", 1.0)))
                    for d in hit.out_atoms_data
                ]
                pkt = CRPPacket(atoms=out_atoms)
                pkt, budget_meta = self.ctx.budget.enforce(pkt)
                outcome = dict(hit.outcome)
                raw_sd = hit.state_diff_data or {"added": {}, "updated": {}, "removed": []}
                sd = StateDiff(
                    added=dict(raw_sd.get("added", {})),
                    updated={**dict(raw_sd.get("updated", {})), "executor_budget": budget_meta},
                    removed=list(raw_sd.get("removed", [])),
                )
                need_llm = bool(outcome.get("need_llm", False))
                hk = outcome.get("handler_key")
                conf = (
                    min(0.85, msg.confidence + 0.1)
                    if outcome.get("status") != "unhandled"
                    else max(0.25, msg.confidence - 0.15)
                )
                await self.ctx.graph_advance(msg.task_id, "execute")
                await self.ctx.publish(
                    AgentMessage(
                        sender=self.agent_id,
                        receiver="critic",
                        intent=Intent.critique,
                        task_id=msg.task_id,
                        crp=pkt,
                        state_diff=sd,
                        confidence=conf,
                        requires_response=True,
                        embedding=self.ctx.embedder.encode_structured(pkt.atoms).tolist(),
                        meta={
                            **meta_base,
                            "crp_cache_hit": True,
                            "executor_need_llm": need_llm,
                            "handler_key": hk,
                        },
                    )
                )
                return

        if engine is None and not self.ctx.settings.use_vm:
            outcome = {"plan_fp": plan_fp, "status": "ok", "artifacts": ["health_endpoint_spec"]}
            pkt = CRPPacket(
                atoms=[
                    CRPAtom(op=CRPOp.OK, args={"plan_fp": plan_fp}),
                    CRPAtom(op=CRPOp.TOOL, args={"t": "spec", "k": "health_endpoint"}),
                ]
            )
            pkt, budget_meta = self.ctx.budget.enforce(pkt)
            sd = StateDiff(added={"result": outcome}, updated={"executor_budget": budget_meta})
            need_llm = False
            hk = "legacy_stub"
        else:
            if self.ctx.settings.use_vm:
                assert bytecode is not None
                eng = engine if engine is not None else CRPExecutionEngine()
                limits = VMSandboxLimits(
                    max_instructions=self.ctx.settings.vm_max_instructions,
                    timeout_sec=self.ctx.settings.vm_timeout_sec,
                    max_memory_estimate=self.ctx.settings.vm_max_memory_estimate,
                )
                vm = CRPVM(engine=eng, limits=limits)
                ctx_sig = (
                    execution_context_signature(ex_ctx)
                    if self.ctx.settings.vm_cache_include_context
                    else None
                )
                vm_cfg = VMRunConfig(
                    register_mode=self.ctx.settings.vm_register_mode,
                    use_typed_registers=self.ctx.settings.vm_typed_registers,
                    bytecode_typed_args=self.ctx.settings.vm_bytecode_typed_args,
                    bytecode_typed_args_strict_extra=self.ctx.settings.vm_bytecode_typed_strict_extra,
                    trace_sample_rate=self.ctx.settings.vm_trace_sample_rate,
                    parallel_segments=self.ctx.settings.vm_parallel_enable,
                    validate_bytecode=True,
                    vm_cache=self.ctx.vm_bytecode_cache,
                    profiler=self.ctx.vm_profiler,
                    jit_enabled=self.ctx.settings.vm_jit_enable,
                    vm_cache_schema=self.ctx.settings.crp_exec_cache_schema,
                    context_signature=ctx_sig,
                    prefix_cache_enabled=True,
                )
                er = vm.run(
                    bytecode,
                    ex_ctx,
                    trace_settings=self.ctx.settings,
                    register_trace_sample_interval=self.ctx.settings.vm_trace_register_sample_interval,
                    config=vm_cfg,
                )
            else:
                assert engine is not None
                er = engine.execute(pkt_work, ex_ctx)

            pkt = CRPPacket(atoms=er.out_atoms)
            pkt, budget_meta = self.ctx.budget.enforce(pkt)
            sd = StateDiff(
                added=dict(er.state_diff.added),
                updated={**dict(er.state_diff.updated), "executor_budget": budget_meta},
                removed=list(er.state_diff.removed),
            )
            outcome = dict(er.outcome)
            need_llm = er.need_llm
            hk = er.handler_key
            if cache is not None and er.handled:
                cache.put(
                    cache_key,
                    outcome=outcome,
                    state_diff_data=sd.model_dump(),
                    out_atoms_data=[{"op": a.op.value, "args": a.args, "w": a.w} for a in pkt.atoms],
                    metrics={
                        "handler": hk,
                        "vm": self.ctx.settings.use_vm,
                        **(
                            {"bytecode_sha256": meta_base.get("bytecode_sha256")}
                            if self.ctx.settings.use_vm
                            else {}
                        ),
                    },
                )

        conf = (
            min(0.85, msg.confidence + 0.1)
            if ((engine is None and not self.ctx.settings.use_vm) or outcome.get("status") != "unhandled")
            else max(0.25, msg.confidence - 0.15)
        )

        await self.ctx.graph_advance(msg.task_id, "execute")
        await self.ctx.publish(
            AgentMessage(
                sender=self.agent_id,
                receiver="critic",
                intent=Intent.critique,
                task_id=msg.task_id,
                crp=pkt,
                state_diff=sd,
                confidence=conf,
                requires_response=True,
                embedding=self.ctx.embedder.encode_structured(pkt.atoms).tolist(),
                meta={
                    **meta_base,
                    "crp_cache_hit": False,
                    "executor_need_llm": need_llm,
                    "handler_key": hk,
                },
            )
        )
