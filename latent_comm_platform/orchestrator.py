# Copyright (c) 2026 John Beimfohr. All rights reserved.
from __future__ import annotations

import asyncio
import hashlib
import time
import copy
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any

from .agents import CriticAgent, ExecutorAgent, MemoryManagerAgent, ParallelWorkerAgent, PlannerAgent
from .agents.base import AgentContext
from .compress import Compressor
from .config import Settings
from .autotune import Autotuner
from .crp_budget import CRPBudget
from .crp_cache import CRPCache
from .crp_compiler import compile_nl_to_crp
from .crp_executor import CRPExecutionEngine
from .crp_learning import CRPLearningStore
from .crp_llm_bridge import crp_to_prompt, normalize_llm_response_to_crp
from .embeddings.factory import build_embedding_provider
from .events import EventBus
from .llm_adapter import LlamaCppGenerator
from .effects import build_model_call_effect, fingerprint_text
from .effect_log import EffectEventType, append_effect_event, lookup_last_model_call_success
from .memory import MemoryStore
from .metrics import TaskMetrics
from .protocol import AgentMessage, CRPAtom, CRPPacket, CRPOp, Intent, StateDiff
from .routing import RoutingPolicy
from .model_effect_cache import ModelEffectCache
from .capabilities import CapabilityKind, build_capability
from .policy import PolicyDecision, PolicyEngine
from .state_diff_engine import apply_state_diff
from .task_graph import NodeStatus, TaskDAG, TaskNode
from .latent_validation import (
    validate_latent_only_message,
    validate_strict_symbolic_message,
)
from .parallel_policy import ParallelPolicy
from .vector_index import VectorIndex
from .vm_bytecode_cache import VMBytecodeCache
from .vm_profiler import VMProfiler
from .speculation import SpeculationManager
from .speculation import PromotionPolicy

@dataclass
class CostTracker:
    started_at: float
    messages: int = 0
    bytes: int = 0

    def record(self, msg: AgentMessage) -> None:
        self.messages += 1
        self.bytes += len(msg.sender) + len(msg.receiver) + len(msg.task_id) + 64
        if msg.crp is not None:
            self.bytes += 32 * len(msg.crp.atoms)
        if msg.embedding is not None:
            self.bytes += 4 * len(msg.embedding)

    def snapshot(self) -> dict[str, Any]:
        return {
            "wall_s": max(0.0, time.time() - self.started_at),
            "messages": self.messages,
            "approx_bytes": self.bytes,
        }


@dataclass
class Orchestrator:
    settings: Settings

    _parallel_dispatched: dict[str, set[str]] = field(default_factory=dict)
    _dag_dispatch_locks: dict[str, asyncio.Lock] = field(default_factory=dict)
    _join_locks: dict[tuple[str, str], asyncio.Lock] = field(default_factory=dict)
    _join_buffers: dict[tuple[str, str], dict[str, Any]] = field(default_factory=dict)
    _llm_circuit_failures: int = 0
    _llm_circuit_open_until: float = 0.0
    _llm_session_calls: int = 0
    publish_audit: list[AgentMessage] | None = field(default=None, init=False, repr=False)

    # Phase 7 distributed (lazy-init when ``LCP_DISTRIBUTED_ENABLE=1``)
    _distributed_transport: Any | None = field(default=None, init=False, repr=False)
    _distributed_coord: Any | None = field(default=None, init=False, repr=False)
    _distributed_procs: list[Any] = field(default_factory=list, init=False, repr=False)
    _distributed_metrics: Any | None = field(default=None, init=False, repr=False)
    _distributed_cache: Any | None = field(default=None, init=False, repr=False)
    _policy_engine: PolicyEngine | None = field(default=None, init=False, repr=False)

    async def _record_and_publish(self, msg: AgentMessage) -> None:
        if self.settings.latent_only:
            validate_latent_only_message(msg)
        if msg.crp is not None:
            if self.settings.strict_symbolic_mode:
                validate_strict_symbolic_message(msg)
            elif self.settings.crp_validate_isa:
                from .crp_isa import validate_packet_atoms

                validate_packet_atoms(msg.crp.atoms, strict_symbolic_mode=False, normalize=True)
        est = len(msg.sender) + len(msg.receiver) + len(msg.task_id) + 64
        if msg.embedding:
            est += 4 * len(msg.embedding)
        na = len(msg.crp.atoms) if msg.crp else 0
        if msg.crp:
            est += 24 * na
        self.metrics.record_perf_advisory(
            bytes_est=est,
            atoms=na,
            limits=(self.settings.perf_target_bytes_per_message, self.settings.perf_target_atoms_per_message),
        )
        self.cost.record(msg)
        self.metrics.record_message(msg)
        st = self._task_state.setdefault(msg.task_id, {})
        apply_state_diff(st, msg.state_diff)

        if self.settings.trace_enabled and msg.receiver == "memory_manager" and msg.meta.get("need_llm"):
            from .trace import trace_event

            trace_event(
                self.settings,
                "llm_invocation_decision",
                {"task_id": msg.task_id, "will_translate": bool(self.settings.llm_enable)},
            )

        out = msg
        if (
            msg.receiver == "memory_manager"
            and msg.meta.get("need_llm")
            and self.settings.llm_enable
        ):
            out = await self._llm_translate_message(msg)

        if self.publish_audit is not None:
            self.publish_audit.append(out)

        await self.bus.publish(out)

    async def _llm_translate_message(self, msg: AgentMessage) -> AgentMessage:
        if self._llm_session_calls >= self.settings.llm_max_calls_per_session:
            self.metrics.record_llm_skipped()
            return msg
        if time.monotonic() < self._llm_circuit_open_until:
            self.metrics.record_llm_skipped()
            m = dict(msg.meta)
            m["llm_skipped"] = "circuit_open"
            return msg.model_copy(update={"meta": m})

        tier = str(msg.meta.get("route_tier") or self.router.tier_for_confidence(msg.confidence))
        if tier == "external" and not self.settings.external_api_enabled:
            self.metrics.record_llm_skipped()
            return msg

        model = self.llm_for_tier(tier)
        if not model or not model.available or msg.crp is None:
            self.metrics.record_llm_skipped()
            return msg

        branch_id = str(msg.meta.get("branch_id") or "")
        is_spec = bool(msg.meta.get("speculative"))

        # Phase 17: policy enforcement (opt-in, deterministic, pre-side-effect).
        if getattr(self.settings, "policy_enable", False):
            if self._policy_engine is None:
                self._policy_engine = PolicyEngine(self.settings)
            pol = self._policy_engine
            self.metrics.record_capability_declared()
            self.metrics.record_policy_check()
            subject = {
                "task_id": msg.task_id,
                "branch_id": branch_id,
                "receiver": msg.receiver,
                "runtime_mode": "speculative" if is_spec else "task",
                "distributed_mode": str(getattr(self.settings, "distributed_mode", "")),
                "replay_mode": str(getattr(self.settings, "effect_replay_mode", "")),
            }
            d, cap, meta = pol.evaluate_model_call(
                model_provider="llama_cpp",
                model_name=str(getattr(model, "gguf_path", "local")),
                subject=subject,
                constraints={"tier": tier},
            )
            if self.settings.trace_enabled:
                from .trace import trace_event

                trace_event(
                    self.settings,
                    "capability_declared",
                    {"task_id": msg.task_id, "branch_id": branch_id, "capability_id": cap.capability_id, "kind": cap.kind.value},
                )
                trace_event(
                    self.settings,
                    "policy_checked",
                    {"capability_id": cap.capability_id, "decision": d.value, "rule_id": str(meta.get("rule_id", ""))},
                )
                if d == PolicyDecision.DENY:
                    trace_event(self.settings, "policy_denied", {"capability_id": cap.capability_id, "rule_id": str(meta.get("rule_id", ""))})
                elif d == PolicyDecision.REQUIRE_APPROVAL:
                    trace_event(
                        self.settings,
                        "policy_requires_approval",
                        {"capability_id": cap.capability_id, "rule_id": str(meta.get("rule_id", ""))},
                    )

            if d == PolicyDecision.DENY:
                self.metrics.record_policy_deny()
                if is_spec:
                    self.metrics.record_speculative_policy_block()
                m = dict(msg.meta)
                m["llm_skipped"] = "policy_denied_model_call"
                return msg.model_copy(update={"meta": m})
            if d == PolicyDecision.REQUIRE_APPROVAL:
                self.metrics.record_policy_requires_approval()
                ar = pol.approval_request_if_needed(
                    decision=d,
                    capability_id=cap.capability_id,
                    rule_id=str(meta.get("rule_id", "")),
                    scope=subject,
                )
                self.metrics.record_approval_requested()
                if self.settings.trace_enabled:
                    from .trace import trace_event

                    trace_event(
                        self.settings,
                        "approval_requested",
                        {"capability_id": cap.capability_id, "approval_id": getattr(ar, "approval_id", "")},
                    )
                m = dict(msg.meta)
                m["llm_translate"] = "approval_required"
                m["approval_id"] = getattr(ar, "approval_id", "")
                return msg.model_copy(update={"meta": m})
        if self.settings.model_effects_enable and is_spec and not self.settings.model_effect_allow_speculation:
            self.metrics.record_llm_skipped()
            self.metrics.record_model_call_blocked()
            if self.settings.trace_enabled:
                from .trace import trace_event

                trace_event(
                    self.settings,
                    "model_call_failed",
                    {"task_id": msg.task_id, "branch_id": branch_id, "blocked": True, "reason": "speculation_disallowed"},
                )
            m = dict(msg.meta)
            m["llm_skipped"] = "model_effect_blocked_speculation"
            return msg.model_copy(update={"meta": m})

        if self.settings.trace_enabled:
            from .trace import trace_event

            trace_event(
                self.settings,
                "llm_invoke",
                {"task_id": msg.task_id, "tier": tier},
            )

        prompt = crp_to_prompt(msg.crp)
        prompt_fp = fingerprint_text(prompt)
        effect_log_path = Path(self.settings.effect_log_path) if (self.settings.effects_enable and self.settings.effect_log_path) else None
        cache: ModelEffectCache | None = None
        if self.settings.model_effects_enable and self.settings.model_effect_cache_enable and self.settings.model_effect_cache_path:
            cache = ModelEffectCache(Path(self.settings.model_effect_cache_path))

        effect = None
        if self.settings.model_effects_enable:
            self.metrics.record_model_call_declared()
            effect = build_model_call_effect(
                task_id=msg.task_id,
                branch_id=branch_id,
                model_provider="llama_cpp",
                model_name=str(getattr(model, "gguf_path", "local")),
                model_version=None,
                temperature=float(self.settings.llm_temperature),
                max_tokens=int(self.settings.llm_max_tokens),
                prompt_fingerprint=prompt_fp,
                replay_mode=str(self.settings.effect_replay_mode),
            )
            if self.settings.trace_enabled:
                from .trace import trace_event

                trace_event(
                    self.settings,
                    "model_call_declared",
                    {"task_id": msg.task_id, "branch_id": branch_id, "effect_id": effect.effect_id, "prompt_fingerprint": prompt_fp},
                )
            if effect_log_path is not None:
                append_effect_event(
                    effect_log_path,
                    EffectEventType.model_call_declared,
                    {
                        "effect_id": effect.effect_id,
                        "task_id": msg.task_id,
                        "branch_id": branch_id,
                        "model_provider": "llama_cpp",
                        "model_name": str(getattr(model, "gguf_path", "local")),
                        "model_version": "",
                        "temperature": float(self.settings.llm_temperature),
                        "max_tokens": int(self.settings.llm_max_tokens),
                        "prompt_fingerprint": prompt_fp,
                        "prompt_text": str(prompt) if self.settings.model_effect_capture_prompts else "",
                    },
                    fsync=False,
                )
        t0 = time.perf_counter()
        ok = False
        timed_out = False
        raw_out = ""
        cache_hit = False
        replay_hit = False

        # Phase 16: deterministic replay/caching
        if effect is not None:
            if cache is not None:
                key = cache.cache_key(
                    effect_fingerprint=effect.args_fingerprint,
                    replay_mode=str(self.settings.effect_replay_mode),
                )
                hit = cache.get(key=key)
                if isinstance(hit, dict) and hit.get("response_text"):
                    raw_out = str(hit.get("response_text") or "")
                    cache_hit = True
                    self.metrics.record_model_call_cached()
                    if self.settings.trace_enabled:
                        from .trace import trace_event

                        trace_event(
                            self.settings,
                            "model_call_cached",
                            {
                                "task_id": msg.task_id,
                                "branch_id": branch_id,
                                "effect_id": effect.effect_id,
                                "response_fingerprint": str(hit.get("response_fingerprint") or ""),
                            },
                        )
                    if effect_log_path is not None:
                        append_effect_event(
                            effect_log_path,
                            EffectEventType.model_call_cached,
                            {"effect_id": effect.effect_id, "response_fingerprint": str(hit.get("response_fingerprint") or "")},
                            fsync=False,
                        )

            if not raw_out and effect_log_path is not None:
                succ = lookup_last_model_call_success(effect_log_path, effect.effect_id)
                if succ and succ.get("response_text"):
                    raw_out = str(succ.get("response_text") or "")
                    replay_hit = True
                    self.metrics.record_model_call_replayed()
                    if self.settings.trace_enabled:
                        from .trace import trace_event

                        trace_event(
                            self.settings,
                            "model_call_replayed",
                            {
                                "task_id": msg.task_id,
                                "branch_id": branch_id,
                                "effect_id": effect.effect_id,
                                "response_fingerprint": str(succ.get("response_fingerprint") or ""),
                            },
                        )
                    if effect_log_path is not None:
                        append_effect_event(
                            effect_log_path,
                            EffectEventType.model_call_replayed,
                            {"effect_id": effect.effect_id, "response_fingerprint": str(succ.get("response_fingerprint") or "")},
                            fsync=False,
                        )

            if (
                not raw_out
                and str(self.settings.effect_replay_mode) in {"replay", "strict"}
                and self.settings.model_effect_require_recorded_on_replay
                and not self.settings.model_effect_allow_reexecute
            ):
                m = dict(msg.meta)
                m["llm_translate"] = "replay_missing_recorded_output"
                return msg.model_copy(update={"meta": m})
        try:
            if not raw_out:
                if effect is not None:
                    self.metrics.record_model_call_executed()
                    if self.settings.trace_enabled:
                        from .trace import trace_event

                        trace_event(
                            self.settings,
                            "model_call_started",
                            {"task_id": msg.task_id, "branch_id": branch_id, "effect_id": effect.effect_id},
                        )
                    if effect_log_path is not None:
                        append_effect_event(
                            effect_log_path,
                            EffectEventType.model_call_started,
                            {"effect_id": effect.effect_id, "task_id": msg.task_id, "branch_id": branch_id},
                            fsync=False,
                        )
                raw_out = await asyncio.wait_for(
                    asyncio.to_thread(
                        lambda: model.generate(
                            prompt,
                            max_tokens=self.settings.llm_max_tokens,
                            temperature=self.settings.llm_temperature,
                        ),
                    ),
                    timeout=self.settings.llm_timeout_sec,
                )
            ok = bool(raw_out and str(raw_out).strip())
        except asyncio.TimeoutError:
            timed_out = True
        except Exception:
            ok = False

        latency_ms = (time.perf_counter() - t0) * 1000.0
        self.metrics.record_llm(ok=ok and not timed_out, latency_ms=latency_ms, timeout=timed_out)
        self._llm_session_calls += 1

        if effect is not None:
            resp_fp = fingerprint_text(str(raw_out or ""))
            if not (ok and not timed_out):
                self.metrics.record_model_call_failed()
            if self.settings.trace_enabled:
                from .trace import trace_event

                trace_event(
                    self.settings,
                    "model_call_succeeded" if (ok and not timed_out) else "model_call_failed",
                    {
                        "task_id": msg.task_id,
                        "branch_id": branch_id,
                        "effect_id": effect.effect_id,
                        "prompt_fingerprint": prompt_fp,
                        "response_fingerprint": resp_fp,
                        "timeout": bool(timed_out),
                        "cached": bool(cache_hit),
                        "replayed": bool(replay_hit),
                    },
                )
            if effect_log_path is not None:
                append_effect_event(
                    effect_log_path,
                    EffectEventType.model_call_succeeded if (ok and not timed_out) else EffectEventType.model_call_failed,
                    {
                        "effect_id": effect.effect_id,
                        "task_id": msg.task_id,
                        "branch_id": branch_id,
                        "prompt_fingerprint": prompt_fp,
                        "response_fingerprint": resp_fp,
                        "timeout": bool(timed_out),
                        "response_text": str(raw_out) if self.settings.model_effect_capture_responses else "",
                    },
                    fsync=False,
                )
            if cache is not None and ok and not timed_out and not cache_hit and not replay_hit and self.settings.model_effect_capture_responses:
                key = cache.cache_key(
                    effect_fingerprint=effect.args_fingerprint,
                    replay_mode=str(self.settings.effect_replay_mode),
                )
                cache.put(
                    key=key,
                    value={
                        "response_text": str(raw_out),
                        "response_fingerprint": resp_fp,
                        "prompt_fingerprint": prompt_fp,
                    },
                )

        if ok and not timed_out:
            self._llm_circuit_failures = 0
        else:
            self._llm_circuit_failures += 1
            if self._llm_circuit_failures >= self.settings.llm_circuit_fail_threshold:
                self._llm_circuit_open_until = time.monotonic() + self.settings.llm_circuit_cooldown_sec

        translated, tmeta = normalize_llm_response_to_crp(str(raw_out or ""))
        if (translated is None or not translated.atoms) and str(raw_out or "").strip():
            # Deterministic compiler fallback on bounded translator output (edge-only).
            fb = compile_nl_to_crp(str(raw_out).strip()[:500])
            translated = CRPPacket(atoms=fb)
            tmeta = {**tmeta, "fallback": "crp_compiler"}
        m = dict(msg.meta)
        m["need_llm"] = False
        m["llm_translated"] = bool(translated and translated.atoms)
        m["llm_translate_detail"] = tmeta
        if translated is None or not translated.atoms:
            m["llm_translate"] = "rejected_or_empty"
            return msg.model_copy(update={"meta": m})

        translated, t_bud = self.budget.enforce(translated)
        merged_atoms = list(msg.crp.atoms) + list(translated.atoms)
        combined = CRPPacket(atoms=merged_atoms)
        combined, _ = self.budget.enforce(combined)
        emb = self.embedder.encode_structured(combined.atoms).tolist()
        m["llm_budget"] = t_bud
        return msg.model_copy(update={"crp": combined, "meta": m, "embedding": emb})

    async def _on_dag_scheduler(self, msg: AgentMessage) -> None:
        await self._fanout_parallel_workers(msg.task_id, msg)

    def trigger_replan(self, *, task_id: str, reason: str, detail: str) -> dict[str, Any]:
        st = self._task_state.setdefault(task_id, {})
        cnt = int(st.get("replan_counter", 0) or 0) + 1
        st["replan_counter"] = cnt
        if self.settings.trace_enabled:
            from .trace import trace_event

            trace_event(
                self.settings,
                "replan_triggered",
                {"task_id": task_id, "replan_counter": cnt, "reason": str(reason), "detail": str(detail)[:128]},
            )
        return {"task_id": task_id, "replan_counter": cnt, "reason": str(reason), "detail": str(detail)[:256]}

    def _ensure_distributed_runtime(self) -> Any | None:
        """Spawn local worker pool (Phase 7) or attach TCP workers (Phase 9)."""

        if not self.settings.distributed_enable:
            if self.settings.distributed_trace:
                from .trace import distributed_trace_event

                distributed_trace_event(self.settings, "tcp_runtime_disabled", {"reason": "distributed_enable=0"})
            return None
        if self._distributed_coord is not None:
            return self._distributed_coord

        from .distributed.cache_directory import CacheDirectory
        from .distributed.coordinator import DistributedCoordinator, DistributedMetrics, start_local_worker_processes
        from .distributed.transport import LocalQueueTransport, parse_tcp_worker_endpoints

        path_s = self.settings.distributed_cache_directory
        if self._distributed_cache is None:
            if path_s:
                loaded = CacheDirectory.load_path(Path(path_s))
                if loaded is not None:
                    self._distributed_cache = loaded
            if self._distributed_cache is None:
                self._distributed_cache = CacheDirectory()
        self._distributed_metrics = DistributedMetrics()

        mode = self.settings.distributed_mode
        if mode == "tcp":
            from .distributed.cluster_registry import ClusterRegistry
            from .distributed.membership import MembershipState
            from .distributed.tcp_transport import TCPTransport

            spec = (self.settings.distributed_tcp_endpoints or "").strip()
            if not spec:
                if self.settings.distributed_trace:
                    from .trace import distributed_trace_event

                    distributed_trace_event(
                        self.settings,
                        "tcp_runtime_disabled",
                        {"reason": "endpoints_empty", "distributed_mode": "tcp"},
                    )
                return None
            try:
                endpoints = parse_tcp_worker_endpoints(spec)
            except ValueError as e:
                if self.settings.distributed_trace:
                    from .trace import distributed_trace_event

                    distributed_trace_event(
                        self.settings,
                        "tcp_endpoint_parse_error",
                        {"distributed_mode": "tcp", "detail": str(e), "endpoints": spec},
                    )
                return None
            if not endpoints:
                if self.settings.distributed_trace:
                    from .trace import distributed_trace_event

                    distributed_trace_event(
                        self.settings,
                        "tcp_runtime_disabled",
                        {"reason": "endpoints_empty", "distributed_mode": "tcp"},
                    )
                return None
            registry = ClusterRegistry()
            membership = MembershipState()
            # Advisory snapshot restore (never revives active members).
            snap_path = getattr(self.settings, "distributed_cluster_snapshot_path", None)
            if snap_path:
                try:
                    from .distributed.cluster_snapshot import ClusterSnapshot

                    snap = ClusterSnapshot.load_path(Path(str(snap_path)))
                    if snap is not None:
                        snap.apply(membership=membership, cache_directory=self._distributed_cache)
                except Exception:
                    pass
            if self.settings.distributed_trace:
                from .trace import distributed_trace_event

                distributed_trace_event(
                    self.settings,
                    "tcp_worker_registry_initialized",
                    {"distributed_mode": "tcp", "tcp_workers_configured": len(endpoints)},
                )
            self._distributed_transport = TCPTransport(
                endpoints,
                registry=registry,
                membership=membership,
                settings=self.settings,
            )
            self._distributed_coord = DistributedCoordinator(
                transport=self._distributed_transport,
                settings=self.settings,
                cache_directory=self._distributed_cache,
                metrics=self._distributed_metrics,
                cluster_registry=registry,
                membership=membership,
            )
            self._distributed_procs = []
            # Optional: mark configured draining workers immediately.
            for wid in getattr(self.settings, "distributed_draining_workers", ()):
                membership.mark_member_draining(str(wid))
            if self.settings.distributed_trace:
                from .trace import distributed_trace_event

                distributed_trace_event(
                    self.settings,
                    "tcp_runtime_enabled",
                    {"distributed_mode": "tcp", "tcp_workers_configured": len(endpoints)},
                )
            return self._distributed_coord

        if mode != "local":
            if self.settings.distributed_trace:
                from .trace import distributed_trace_event

                distributed_trace_event(
                    self.settings,
                    "tcp_runtime_disabled",
                    {"reason": "distributed_mode_not_supported", "distributed_mode": str(mode)},
                )
            return None

        import multiprocessing as mp

        ctx = mp.get_context("spawn")
        n = max(1, int(self.settings.distributed_workers))
        ids = [f"w{i}" for i in range(n)]
        self._distributed_transport = LocalQueueTransport(ids, ctx=ctx)
        self._distributed_coord = DistributedCoordinator(
            transport=self._distributed_transport,
            settings=self.settings,
            cache_directory=self._distributed_cache,
            metrics=self._distributed_metrics,
        )
        self._distributed_procs = start_local_worker_processes(
            self._distributed_transport,
            trace=bool(self.settings.distributed_trace),
        )
        return self._distributed_coord

    async def _fanout_parallel_workers_distributed(
        self,
        task_id: str,
        plan_msg: AgentMessage,
        dag: TaskDAG,
        ready: list[TaskNode],
        coord: Any,
    ) -> None:
        from .distributed.dag_scheduler import DistributedDAGScheduler, join_id_for_branch
        from .distributed.merge import merge_state_diffs_deterministic

        dispatched = self._parallel_dispatched.setdefault(task_id, set())
        to_run: list[TaskNode] = []
        for n in ready:
            if n.id in dispatched:
                continue
            dispatched.add(n.id)
            dag.mark(n.id, NodeStatus.running)
            to_run.append(n)
        if not to_run or plan_msg.crp is None:
            return

        sched = DistributedDAGScheduler(self.settings)
        units = sched.build_work_units(task_id, plan_msg.crp, to_run, dag)

        def run_batch() -> list[dict[str, Any]]:
            return coord.execute_batch(units)

        results = await asyncio.to_thread(run_batch)
        items: list[tuple[str, StateDiff]] = []
        for r in sorted(results, key=lambda x: str(x.get("node_id", ""))):
            items.append((str(r.get("node_id", "")), StateDiff.model_validate(r.get("state_diff") or {})))
        # Phase 14 isolation: do NOT apply speculative branch diffs until commit.
        non_spec_items: list[tuple[str, StateDiff]] = []
        for nid, sd in items:
            node = dag.nodes.get(nid)
            if node is not None and getattr(node, "speculative", False):
                continue
            non_spec_items.append((nid, sd))
        merged = merge_state_diffs_deterministic(non_spec_items, use_typed_merge=bool(self.settings.distributed_typed_merge))
        apply_state_diff(self._task_state.setdefault(task_id, {}), merged)
        join_id = join_id_for_branch(dag, to_run[0].id)
        for r in sorted(results, key=lambda x: str(x.get("node_id", ""))):
            atoms_out: list[CRPAtom] = []
            for a in r.get("out_atoms") or []:
                atoms_out.append(
                    CRPAtom(
                        op=CRPOp(str(a.get("op"))),
                        args=dict(a.get("args") or {}),
                        w=float(a.get("w", 1.0)),
                    )
                )
            if not atoms_out:
                atoms_out = [CRPAtom(op=CRPOp.OK, args={"branch": str(r.get("node_id", "")), "distributed": "empty"})]
            pkt = CRPPacket(atoms=atoms_out)
            pkt, _ = self.budget.enforce(pkt)
            frag = dict(r.get("fragment") or {})
            frag["join_id"] = join_id
            if r.get("failure"):
                frag["status"] = "failed"
            # Include decision inputs (confidence/cost) if present.
            if "confidence" in r:
                frag["confidence"] = r.get("confidence")
            if "estimated_cost" in r:
                frag["estimated_cost"] = r.get("estimated_cost")
            await self._merge_parallel_branch(
                task_id,
                branch_id=str(r.get("node_id", "")),
                join_id=join_id,
                fragment=frag,
                crp=pkt,
                state_diff=StateDiff.model_validate(r.get("state_diff") or {}),
            )

    async def _fanout_parallel_workers(self, task_id: str, plan_msg: AgentMessage) -> None:
        if task_id not in self._dag_dispatch_locks:
            self._dag_dispatch_locks[task_id] = asyncio.Lock()
        async with self._dag_dispatch_locks[task_id]:
            dag = self._graphs.get(task_id)
            if dag is None:
                return
            ready = [n for n in dag.ready() if n.assigned_agent == "parallel_worker"]
            if not ready:
                return
            # Phase 14 speculation: deterministically add speculative branches off plan.
            if getattr(self.settings, "speculation_enable", False) and plan_msg.crp is not None:
                plan_fp = plan_msg.crp.fingerprint_stable(intent=Intent.plan, task_id=task_id, state_diff=None)
                branches = []
                if getattr(self.settings, "policy_enable", False):
                    if self._policy_engine is None:
                        self._policy_engine = PolicyEngine(self.settings)
                    pol = self._policy_engine
                    self.metrics.record_capability_declared()
                    self.metrics.record_policy_check()
                    subject = {
                        "task_id": task_id,
                        "branch_id": "",
                        "receiver": "dag_scheduler",
                        "runtime_mode": "task",
                        "distributed_mode": str(getattr(self.settings, "distributed_mode", "")),
                        "replay_mode": str(getattr(self.settings, "effect_replay_mode", "")),
                    }
                    cap = build_capability(kind=CapabilityKind.SPECULATION, target="speculation", scope=subject)
                    d, meta = pol.evaluate_capability(cap, subject=subject)
                    if self.settings.trace_enabled:
                        from .trace import trace_event

                        trace_event(
                            self.settings,
                            "capability_declared",
                            {"task_id": task_id, "capability_id": cap.capability_id, "kind": cap.kind.value},
                        )
                        trace_event(
                            self.settings,
                            "policy_checked",
                            {"capability_id": cap.capability_id, "decision": d.value, "rule_id": str(meta.get("rule_id", ""))},
                        )
                        if d != PolicyDecision.ALLOW:
                            trace_event(self.settings, "policy_denied", {"capability_id": cap.capability_id, "rule_id": str(meta.get("rule_id", ""))})
                    if d == PolicyDecision.ALLOW:
                        branches = self.speculation.create_branches(task_id=task_id, parent_node_id="plan", plan_fp=plan_fp)
                    else:
                        self.metrics.record_policy_deny()
                        self.metrics.record_speculative_policy_block()
                else:
                    branches = self.speculation.create_branches(task_id=task_id, parent_node_id="plan", plan_fp=plan_fp)
                chosen = self.speculation.schedule_branches(branches)
                if chosen:
                    join = dag.nodes.get("join1")
                    if join is not None:
                        # Ensure join waits on speculative nodes too.
                        deps = list(join.dependencies)
                        for b in chosen:
                            if b.branch_id not in dag.nodes:
                                dag.add(
                                    TaskNode(
                                        id=b.branch_id,
                                        dependencies=["plan"],
                                        assigned_agent="parallel_worker",
                                        intent=Intent.execute,
                                        speculative=True,
                                        branch_id=b.branch_id,
                                        parent_node_id="plan",
                                        hypothesis_signature=b.hypothesis_signature,
                                        branch_group_id="spec_plan",
                                    )
                                )
                                deps.append(b.branch_id)
                        join.dependencies = sorted(list(dict.fromkeys(deps)))
                        ready = [n for n in dag.ready() if n.assigned_agent == "parallel_worker"]
                        if self.settings.trace_enabled:
                            from .trace import trace_event

                            for b in chosen:
                                trace_event(
                                    self.settings,
                                    "speculation_branch_created",
                                    {
                                        "task_id": task_id,
                                        "branch_id": b.branch_id,
                                        "parent_node_id": b.parent_node_id,
                                        "hypothesis_signature": b.hypothesis_signature,
                                    },
                                )
            coord = self._ensure_distributed_runtime()
            if coord is not None:
                await self._fanout_parallel_workers_distributed(task_id, plan_msg, dag, ready, coord)
                return
            if self.settings.trace_enabled:
                from .trace import trace_event

                trace_event(
                    self.settings,
                    "dag_fanout",
                    {"task_id": task_id, "parallel_workers": [n.id for n in ready]},
                )
            sem = asyncio.Semaphore(self.settings.dag_max_concurrent)
            dispatched = self._parallel_dispatched.setdefault(task_id, set())

            async def launch(n: TaskNode) -> None:
                async with sem:
                    if n.id in dispatched:
                        return
                    dispatched.add(n.id)
                    dag.mark(n.id, NodeStatus.running)
                    child = AgentMessage(
                        sender="dag_scheduler",
                        receiver="parallel_worker",
                        intent=Intent.execute,
                        task_id=task_id,
                        crp=plan_msg.crp,
                        confidence=plan_msg.confidence,
                        requires_response=True,
                        meta={
                            "dag_node_id": n.id,
                            "join_id": "join1",
                            "mode": plan_msg.meta.get("mode", "latent"),
                            **(
                                {
                                    "speculative": True,
                                    "branch_id": n.branch_id or n.id,
                                    "parent_node_id": n.parent_node_id or "plan",
                                    "hypothesis_signature": n.hypothesis_signature or "",
                                }
                                if n.speculative
                                else {}
                            ),
                        },
                        embedding=self.embedder.encode_structured(plan_msg.crp.atoms).tolist()
                        if plan_msg.crp
                        else None,
                    )
                    await self._record_and_publish(child)

            results = await asyncio.gather(*[launch(n) for n in ready], return_exceptions=True)
            dag = self._graphs.get(task_id)
            if dag is None:
                return
            for n, res in zip(ready, results):
                if isinstance(res, Exception):
                    dag.mark(n.id, NodeStatus.failed)

    async def _merge_parallel_branch(
        self,
        task_id: str,
        *,
        branch_id: str,
        join_id: str,
        fragment: dict[str, Any],
        crp: CRPPacket | None = None,
        state_diff: StateDiff | None = None,
    ) -> None:
        key = (task_id, join_id)
        if key not in self._join_locks:
            self._join_locks[key] = asyncio.Lock()
        async with self._join_locks[key]:
            dag = self._graphs.get(task_id)
            if dag is None:
                return
            buf = self._join_buffers.setdefault(key, {})
            buf[branch_id] = {"fragment": fragment, "crp": crp, "state_diff": state_diff}
            st_mark = str(fragment.get("status", ""))
            dag.mark(
                branch_id,
                NodeStatus.failed if st_mark in {"failed", "timeout"} else NodeStatus.done,
            )

            join_node = dag.nodes.get(join_id)
            if join_node is None:
                return
            deps = set(join_node.dependencies)
            if not deps.issubset(buf.keys()):
                return

            dag.mark(join_id, NodeStatus.done)
            branches = {bid: buf[bid]["fragment"] for bid in sorted(deps)}
            # Phase 14: if any speculative deps exist, commit one deterministically and discard others.
            speculative_deps = [bid for bid in sorted(deps) if dag.nodes.get(bid) is not None and dag.nodes[bid].speculative]
            committed_id: str | None = None
            discarded_ids: list[str] = []
            if speculative_deps:
                # Store full speculative result meta + base state snapshot for later promotion decisions.
                base_state = copy.deepcopy(self._task_state.setdefault(task_id, {}))
                groups = self._task_state.setdefault(task_id, {}).setdefault("_speculation_groups", {})
                grp: dict[str, Any] = {
                    "join_id": join_id,
                    "parent_node_id": "plan",
                    "base_state": base_state,
                    "original_commit": None,
                    "failed_committed": None,
                    "promoted_replacement": None,
                    "promotion_reason": "",
                    "replan_reason": "",
                    "branch_results": {},
                }
                # Deterministic score-based commit choice.
                metas: list[dict[str, Any]] = []
                for bid in speculative_deps:
                    node = dag.nodes[bid]
                    sd = buf.get(bid, {}).get("state_diff")
                    has_valid_sd = isinstance(sd, StateDiff)
                    st0 = str(branches.get(bid, {}).get("status", "")) or ("failed" if node.status == NodeStatus.failed else "ok")
                    metas.append(
                        {
                            "branch_id": bid,
                            "status": st0,
                            "confidence": branches.get(bid, {}).get("confidence"),
                            "estimated_cost": branches.get(bid, {}).get("estimated_cost"),
                        }
                    )
                    grp["branch_results"][bid] = {
                        "branch_id": bid,
                        "status": st0,
                        "confidence": branches.get(bid, {}).get("confidence"),
                        "estimated_cost": branches.get(bid, {}).get("estimated_cost"),
                        "hypothesis_signature": str(node.hypothesis_signature or ""),
                        "parent_node_id": str(node.parent_node_id or ""),
                        "has_valid_state_diff": bool(has_valid_sd),
                        "state_diff_dump": (sd.model_dump() if isinstance(sd, StateDiff) else None),
                        "failure_reason": str(branches.get(bid, {}).get("reason", "")),
                        "discard_reason": "",
                        "commit_decision_inputs": {},
                        "effects": list(branches.get(bid, {}).get("effects") or []),
                    }
                metas.sort(key=lambda m: self.speculation.score_branch(m), reverse=True)
                committed_id = str(metas[0]["branch_id"])
                discarded_ids = [bid for bid in speculative_deps if bid != committed_id]
                grp["original_commit"] = committed_id
                for did in discarded_ids:
                    self.speculation.discard_branch(did)
                    grp["branch_results"][did]["discard_reason"] = "commit_other_branch"
                    if self.settings.trace_enabled:
                        from .trace import trace_event

                        trace_event(
                            self.settings,
                            "speculation_branch_discarded",
                            {
                                "task_id": task_id,
                                "branch_id": did,
                                "parent_node_id": str(dag.nodes[did].parent_node_id or ""),
                                "hypothesis_signature": str(dag.nodes[did].hypothesis_signature or ""),
                                "discard_reason": "commit_other_branch",
                            },
                        )
                self.speculation.commit_branch(committed_id)
                grp["branch_results"][committed_id]["commit_decision_inputs"] = {
                    "status": branches.get(committed_id, {}).get("status", ""),
                    "confidence": branches.get(committed_id, {}).get("confidence"),
                    "estimated_cost": branches.get(committed_id, {}).get("estimated_cost"),
                }
                if self.settings.trace_enabled:
                    from .trace import trace_event

                    trace_event(
                        self.settings,
                        "speculation_branch_committed",
                        {
                            "task_id": task_id,
                            "branch_id": committed_id,
                            "parent_node_id": str(dag.nodes[committed_id].parent_node_id or ""),
                            "hypothesis_signature": str(dag.nodes[committed_id].hypothesis_signature or ""),
                            "commit_reason": "score_best",
                            "decision_inputs": {
                                "status": branches.get(committed_id, {}).get("status", ""),
                                "confidence": branches.get(committed_id, {}).get("confidence"),
                                "estimated_cost": branches.get(committed_id, {}).get("estimated_cost"),
                            },
                        },
                    )
                # Apply committed speculative state diff (authoritative) now.
                sd = buf.get(committed_id, {}).get("state_diff")
                if isinstance(sd, StateDiff):
                    # Phase 15: speculative external write safety.
                    if getattr(self.settings, "effects_enable", False) and getattr(
                        self.settings, "effect_block_speculative_writes", True
                    ):
                        effs = grp["branch_results"].get(committed_id, {}).get("effects") or []
                        unsafe = [e for e in effs if str((e or {}).get("kind", "")).upper() in {"WRITE_EXTERNAL", "NETWORK_CALL", "STATEFUL_TOOL"}]
                        if unsafe:
                            if self.settings.trace_enabled:
                                from .trace import trace_event

                                trace_event(
                                    self.settings,
                                    "effect_blocked",
                                    {"task_id": task_id, "branch_id": committed_id, "reason": "speculative_write_blocked"},
                                )
                            # Do not apply; force deterministic replan.
                            _ = self.trigger_replan(task_id=task_id, reason="execution_failure", detail="speculative_write_blocked")
                        else:
                            apply_state_diff(self._task_state.setdefault(task_id, {}), sd)
                    else:
                        apply_state_diff(self._task_state.setdefault(task_id, {}), sd)
                # Remove discarded branches from the join payload (no state leakage).
                for did in discarded_ids:
                    branches.pop(did, None)
                groups[str(join_id)] = grp
            pkt = CRPPacket(
                atoms=[
                    CRPAtom(
                        op=CRPOp.OK,
                        args={"join": join_id, "branches": ",".join(sorted(deps))},
                    )
                ]
            )
            pkt, bmeta = self.budget.enforce(pkt)
            crit = AgentMessage(
                sender="dag_join",
                receiver="critic",
                intent=Intent.critique,
                task_id=task_id,
                crp=pkt,
                state_diff=StateDiff(
                    added={
                        "parallel_join": branches,
                        **(
                            {
                                "speculation": {
                                    "committed": committed_id,
                                    "discarded": discarded_ids,
                                    "commit_reason": "score_best" if speculative_deps else "",
                                }
                            }
                            if speculative_deps
                            else {}
                        ),
                    },
                    updated={"join_budget": bmeta},
                ),
                confidence=0.55,
                requires_response=True,
                meta={"from_join": join_id, "mode": self._task_state.get(task_id, {}).get("mode", "latent")},
                embedding=self.embedder.encode_structured(pkt.atoms).tolist(),
            )
            buf.clear()
            await self._record_and_publish(crit)

    def _handle_failed_committed_speculation(
        self,
        *,
        task_id: str,
        join_id: str,
        failed_committed_branch_id: str,
        reason: str,
    ) -> dict[str, Any]:
        """
        Phase 14 failure policy: if committed speculative branch later fails, deterministically
        promote the best surviving speculative candidate (same score function) or trigger replan.
        """

        st = self._task_state.setdefault(task_id, {})
        groups = st.get("_speculation_groups") or {}
        grp = groups.get(str(join_id))
        if not isinstance(grp, dict):
            return {"action": "noop"}
        self.speculation.failed_commit_retries += 1
        grp["failed_committed"] = str(failed_committed_branch_id)

        policy = PromotionPolicy(promote_partial=bool(getattr(self.settings, "speculation_promote_partial", False)))
        promotable = policy.promotable_statuses()

        # Re-score using the same score function; exclude failed committed; require valid buffered diff.
        candidates: list[dict[str, Any]] = []
        for bid, meta in sorted((grp.get("branch_results") or {}).items(), key=lambda x: str(x[0])):
            if not isinstance(meta, dict):
                continue
            if str(bid) == str(failed_committed_branch_id):
                continue
            status = str(meta.get("status", "")).lower()
            if status not in promotable:
                continue
            if not bool(meta.get("has_valid_state_diff", False)):
                continue
            candidates.append(
                {
                    "branch_id": str(bid),
                    "status": status,
                    "confidence": meta.get("confidence"),
                    "estimated_cost": meta.get("estimated_cost"),
                }
            )
        candidates.sort(key=lambda m: self.speculation.score_branch(m), reverse=True)

        if candidates:
            promoted = str(candidates[0]["branch_id"])
            grp["promoted_replacement"] = promoted
            grp["promotion_reason"] = "committed_failed_rerank"
            self.speculation.branches_promoted += 1
            # Restore base state, then apply only promoted buffered diff.
            base_state = grp.get("base_state")
            if isinstance(base_state, dict):
                self._task_state[task_id] = copy.deepcopy(base_state)
            # Apply promoted diff
            sd_dump = grp["branch_results"].get(promoted, {}).get("state_diff_dump")
            if not isinstance(sd_dump, dict):
                grp["replan_reason"] = "promotion_missing_buffer"
            else:
                sd = StateDiff.model_validate(sd_dump)
                apply_state_diff(self._task_state.setdefault(task_id, {}), sd)
                if self.settings.trace_enabled:
                    from .trace import trace_event

                    trace_event(
                        self.settings,
                        "speculation_branch_promoted",
                        {
                            "task_id": task_id,
                            "promoted_branch_id": promoted,
                            "failed_committed_branch_id": str(failed_committed_branch_id),
                            "promotion_reason": "committed_failed_rerank",
                            "decision_inputs": {
                                "status": str(grp["branch_results"][promoted].get("status", "")),
                                "confidence": grp["branch_results"][promoted].get("confidence"),
                                "estimated_cost": grp["branch_results"][promoted].get("estimated_cost"),
                            },
                            "hypothesis_signature": str(grp["branch_results"][promoted].get("hypothesis_signature", "")),
                            "parent_node_id": str(grp["branch_results"][promoted].get("parent_node_id", "")),
                        },
                    )
                return {"action": "promote", "promoted_branch_id": promoted}

        # No promotable candidate => deterministic replan.
        grp["replan_reason"] = "failed_committed_no_promotable"
        self.speculation.replans_after_failed_commit += 1
        if self.settings.trace_enabled:
            from .trace import trace_event

            trace_event(
                self.settings,
                "speculation_replan_after_failed_commit",
                {
                    "task_id": task_id,
                    "failed_committed_branch_id": str(failed_committed_branch_id),
                    "replan_reason": "failed_committed_no_promotable",
                    "parent_node_id": str(grp.get("parent_node_id", "")),
                },
            )
        _ = self.trigger_replan(task_id=task_id, reason="execution_failure", detail=str(reason))
        return {"action": "replan"}

    def __post_init__(self) -> None:
        self.bus = EventBus()
        self.stop_event = asyncio.Event()
        self.embedder = build_embedding_provider(self.settings)
        self.compressor = Compressor()

        vector_index: VectorIndex | None = None
        if self.settings.vector_index_backend != "none":
            vector_index = VectorIndex(dim=self.embedder.dim, backend=self.settings.vector_index_backend)

        self.memory = MemoryStore(
            db_path=self.settings.db_path,
            embedder=self.embedder,
            compressor=self.compressor,
            vector_index=vector_index,
        )
        self.learning = CRPLearningStore(db_path=self.settings.db_path, embedder=self.embedder)
        self.budget = CRPBudget(max_atoms=self.settings.crp_max_atoms, max_bytes=self.settings.crp_max_bytes)
        self.crp_cache = (
            CRPCache(
                ttl_sec=self.settings.crp_cache_ttl_sec,
                max_entries=self.settings.crp_cache_max_entries,
            )
            if self.settings.crp_cache_enabled
            else None
        )
        self.crp_engine = CRPExecutionEngine()
        self.vm_profiler = (
            VMProfiler(
                hot_min_executions=self.settings.vm_hot_threshold,
                hot_top_percent=self.settings.vm_hot_top_percent,
            )
            if self.settings.use_vm
            else None
        )
        self.vm_bytecode_cache = (
            VMBytecodeCache(
                ttl_sec=self.settings.crp_cache_ttl_sec,
                max_entries=min(5000, self.settings.crp_cache_max_entries),
            )
            if self.settings.use_vm and self.settings.vm_bytecode_cache_enabled
            else None
        )
        self.parallel_policy = ParallelPolicy()
        self._autotuner = Autotuner()
        self.speculation = SpeculationManager(self.settings)
        self.router = RoutingPolicy(
            confidence_floor=self.settings.confidence_floor,
            medium_gate=self.settings.confidence_medium,
            large_gate=self.settings.confidence_large,
        )
        self.cost = CostTracker(started_at=time.time())
        self.metrics = TaskMetrics()
        self._task_state: dict[str, dict[str, Any]] = {}
        self._graphs: dict[str, TaskDAG] = {}
        self._task_starts: dict[str, float] = {}

        def _make_llm(path: str | None) -> LlamaCppGenerator | None:
            if not path:
                return None
            return LlamaCppGenerator(
                gguf_path=path,
                n_ctx=self.settings.llama_n_ctx,
                n_threads=self.settings.llama_n_threads,
            )

        self.llm_small = _make_llm(self.settings.llm_small_gguf or self.settings.llama_gguf_path)
        self.llm_medium = _make_llm(self.settings.llm_medium_gguf)
        self.llm_large = _make_llm(self.settings.llm_large_gguf)

        async def publish(msg: AgentMessage) -> None:
            await self._record_and_publish(msg)

        async def graph_advance(task_id: str, stage: str) -> None:
            dag = self._graphs.get(task_id)
            if dag is not None and stage in dag.nodes:
                dag.mark(stage, NodeStatus.done)

        async def finalize_task(task_id: str, terminal_msg: AgentMessage) -> None:
            st = self._task_state.get(task_id, {})
            success = bool(st.get("critique", {}).get("ok", False))
            t0 = self._task_starts.get(task_id, time.perf_counter())
            latency_ms = (time.perf_counter() - t0) * 1000.0
            if terminal_msg.crp is not None:
                await self.learning.record_outcome(
                    pkt=terminal_msg.crp,
                    success=success,
                    latency_ms=latency_ms,
                    atom_count=len(terminal_msg.crp.atoms),
                    packet_bytes=self.budget.packet_bytes(terminal_msg.crp),
                    intent=terminal_msg.intent,
                    task_id=terminal_msg.task_id,
                    state_diff=terminal_msg.state_diff,
                )
            self.metrics.finish_task(success=success, start_mono=t0)

        self._finalize_task = finalize_task

        async def suggest_crp_rewrite(pkt: CRPPacket) -> CRPPacket | None:
            if not self.settings.crp_learning_rewrite:
                return None
            return await self.learning.suggest_prioritized_packet(pkt)

        ctx = AgentContext(
            embedder=self.embedder,
            memory=self.memory,
            settings=self.settings,
            publish=publish,
            budget=self.budget,
            router=self.router,
            learning=self.learning,
            get_task_state=lambda tid: dict(self._task_state.get(tid, {})),
            get_dag=lambda tid: self._graphs.get(tid),
            graph_advance=graph_advance,
            merge_parallel_branch=self._merge_parallel_branch,
            finalize_task=finalize_task,
            crp_engine=self.crp_engine,
            crp_cache=self.crp_cache,
            suggest_crp_rewrite=suggest_crp_rewrite,
            vm_profiler=self.vm_profiler,
            vm_bytecode_cache=self.vm_bytecode_cache,
        )

        self.planner = PlannerAgent(agent_id="planner", ctx=ctx)
        self.executor = ExecutorAgent(agent_id="executor", ctx=ctx)
        self.critic = CriticAgent(agent_id="critic", ctx=ctx)
        self.memory_manager = MemoryManagerAgent(agent_id="memory_manager", ctx=ctx)
        self.parallel_worker = ParallelWorkerAgent(agent_id="parallel_worker", ctx=ctx)

        self.bus.subscribe("planner", self.planner.handle)
        self.bus.subscribe("executor", self.executor.handle)
        self.bus.subscribe("critic", self.critic.handle)
        self.bus.subscribe("memory_manager", self.memory_manager.handle)
        self.bus.subscribe("parallel_worker", self.parallel_worker.handle)
        self.bus.subscribe("dag_scheduler", self._on_dag_scheduler)

    async def init(self) -> None:
        await self.memory.init()
        await self.learning.init()
        if self.settings.vector_index_rebuild_on_start and self.memory.vector_index is not None:
            await self.memory.vector_index.rebuild_from_db(self.memory.fetch_embeddings_for_reindex)

    async def start(self) -> None:
        asyncio.create_task(self.bus.run(stop_event=self.stop_event))

    async def shutdown(self) -> None:
        self.stop_event.set()
        if self._distributed_coord is not None:
            try:
                self._distributed_coord.shutdown_workers()
            except Exception:
                pass
            for p in self._distributed_procs:
                p.join(timeout=3.0)
                if getattr(p, "is_alive", lambda: False)():
                    p.terminate()
            self._distributed_procs.clear()
            path_s = self.settings.distributed_cache_directory
            if path_s and self._distributed_cache is not None:
                try:
                    self._distributed_cache.save_path(Path(path_s))
                except Exception:
                    pass

    def _goal_fingerprint(self, goal: str) -> str:
        return hashlib.blake2b(goal.encode("utf-8"), digest_size=8).hexdigest()

    async def submit_task(self, *, task_id: str, goal: str, mode: str = "latent") -> None:
        self._task_starts[task_id] = time.perf_counter()
        self.metrics.record_task_submitted()

        meta: dict[str, Any] = {"goal_fp": self._goal_fingerprint(goal), "mode": mode}
        compiled = compile_nl_to_crp(goal)
        compiled.insert(0, CRPAtom(op=CRPOp.GOAL, args={"fp": meta["goal_fp"]}))
        atom_count = len(compiled)
        if self.settings.dag_adaptive_parallel:
            sched = self.parallel_policy.decide(
                TaskDAG.parallel_two_branches(task_id),
                atom_count=atom_count,
                metrics=self.metrics.snapshot(),
                force_parallel_capable=True,
            )
            dag = TaskDAG.parallel_two_branches(task_id) if sched == "parallel" else TaskDAG.default_linear(task_id)
            meta["dag_schedule"] = sched
        elif self.settings.dag_use_parallel_graph:
            dag = TaskDAG.parallel_two_branches(task_id)
        else:
            dag = TaskDAG.default_linear(task_id)
        self._graphs[task_id] = dag
        dag.mark("plan", NodeStatus.running)

        pkt = CRPPacket(atoms=compiled)
        pkt, budget_meta = self.budget.enforce(pkt)
        meta["crp_budget"] = budget_meta

        text: str | None = None
        if self.settings.latent_only:
            text = None
        elif mode == "text":
            text = goal
            meta["goal"] = goal

        hints = await self.learning.find_similar(pkt, top_k=2)
        if hints:
            meta["crp_hints"] = hints

        added0: dict[str, Any] = {"goal_fp": meta["goal_fp"], "mode": mode}
        if "dag_schedule" in meta:
            added0["dag_schedule"] = meta["dag_schedule"]
        ingress = AgentMessage(
            sender="api",
            receiver="planner",
            intent=Intent.plan,
            task_id=task_id,
            confidence=0.6,
            requires_response=True,
            text=text,
            crp=pkt,
            embedding=self.embedder.encode_structured(pkt.atoms).tolist(),
            state_diff=StateDiff(added=added0),
            meta=meta,
        )
        if self.settings.trace_enabled:
            from .trace import trace_event

            trace_event(
                self.settings,
                "dag_schedule_decision",
                {
                    "task_id": task_id,
                    "dag_schedule": meta.get("dag_schedule"),
                    "dag_adaptive_parallel": self.settings.dag_adaptive_parallel,
                },
            )
        await self._record_and_publish(ingress)

    def get_task_state(self, task_id: str) -> dict[str, Any]:
        return dict(self._task_state.get(task_id, {}))

    def metrics_snapshot(self) -> dict[str, Any]:
        snap = self.metrics.snapshot()
        snap["perf_targets"] = {
            "max_bytes_per_message": self.settings.perf_target_bytes_per_message,
            "max_atoms_per_message": self.settings.perf_target_atoms_per_message,
            "max_llm_fraction": self.settings.perf_target_llm_task_fraction,
            "llm_fraction_vs_target_ok": (snap["llm_calls_per_task_avg"] <= self.settings.perf_target_llm_task_fraction),
        }
        if self.crp_cache is not None:
            snap["crp_cache"] = self.crp_cache.stats()
        if self.vm_profiler is not None:
            snap["vm_profiler"] = self.vm_profiler.snapshot()
        if self.vm_bytecode_cache is not None:
            snap["vm_bytecode_cache"] = self.vm_bytecode_cache.stats()
        if self.settings.autotune_hints:
            snap["autotune_hints"] = self._autotuner.suggest(self.settings, snap)
        if self._distributed_metrics is not None:
            snap["distributed"] = self._distributed_metrics.snapshot(self.settings)
        # Phase 9 hardening: surface TCP runtime truth (config + runtime state).
        tcp_workers_configured = 0
        tcp_workers_registered = 0
        tcp_runtime_active = False
        if getattr(self.settings, "distributed_enable", False) and getattr(self.settings, "distributed_mode", "") == "tcp":
            from .distributed.transport import parse_tcp_worker_endpoints

            spec = (getattr(self.settings, "distributed_tcp_endpoints", None) or "").strip()
            if spec:
                try:
                    tcp_workers_configured = len(parse_tcp_worker_endpoints(spec))
                except ValueError:
                    tcp_workers_configured = 0
            try:
                from .distributed.tcp_transport import TCPTransport

                tcp_runtime_active = (
                    self._distributed_coord is not None
                    and isinstance(getattr(self._distributed_coord, "transport", None), TCPTransport)
                )
            except Exception:
                tcp_runtime_active = False
            reg = getattr(self._distributed_coord, "cluster_registry", None)
            if reg is not None and getattr(reg, "workers", None):
                tcp_workers_registered = sum(1 for w in reg.workers.values() if getattr(w, "registered", False))
        snap["distributed_cluster"] = {
            "distributed_mode": str(getattr(self.settings, "distributed_mode", "local")),
            "tcp_workers_configured": int(tcp_workers_configured),
            "tcp_workers_registered": int(tcp_workers_registered),
            "tcp_runtime_active": bool(tcp_runtime_active),
        }
        # Phase 10: membership + routing truth (best-effort, backward compatible).
        cm_total = cm_active = cm_draining = cm_offline = 0
        if self._distributed_coord is not None:
            ms = getattr(self._distributed_coord, "membership", None)
            if ms is not None:
                c = ms.snapshot_counts()
                cm_total = int(c.get("total", 0))
                cm_active = int(c.get("active", 0))
                cm_draining = int(c.get("draining", 0))
                cm_offline = int(c.get("offline", 0))
        snap["cluster_control_plane"] = {
            "cluster_members_total": cm_total,
            "cluster_members_active": cm_active,
            "cluster_members_draining": cm_draining,
            "cluster_members_offline": cm_offline,
        }
        snap["speculation"] = {
            "speculation_branches_created": int(getattr(self.speculation, "branches_created", 0)),
            "speculation_branches_committed": int(getattr(self.speculation, "branches_committed", 0)),
            "speculation_branches_discarded": int(getattr(self.speculation, "branches_discarded", 0)),
            "speculation_branches_promoted": int(getattr(self.speculation, "branches_promoted", 0)),
            "speculation_failed_commit_retries": int(getattr(self.speculation, "failed_commit_retries", 0)),
            "speculation_replans_after_failed_commit": int(getattr(self.speculation, "replans_after_failed_commit", 0)),
            "speculation_time_wasted_ms": float(getattr(self.speculation, "speculation_time_wasted_ms", 0.0)),
            "speculation_time_saved_ms": float(getattr(self.speculation, "speculation_time_saved_ms", 0.0)),
            "replans_triggered": int(getattr(self.speculation, "replans_triggered", 0)),
            "replans_successful": int(getattr(self.speculation, "replans_successful", 0)),
        }
        return snap

    def llm_for_tier(self, tier: str) -> LlamaCppGenerator | None:
        if tier == "small":
            return self.llm_small
        if tier == "medium":
            return self.llm_medium or self.llm_small
        if tier == "large":
            return self.llm_large or self.llm_medium or self.llm_small
        return None
