# Copyright (c) 2026 John Beimfohr. All rights reserved.
from __future__ import annotations

from dataclasses import dataclass
from pathlib import Path
import os
from typing import Literal

EmbeddingBackend = Literal["hash", "gguf", "transformer"]
VectorBackend = Literal["none", "faiss", "hnswlib"]


@dataclass(frozen=True)
class Settings:
    # Storage
    db_path: Path = Path(os.getenv("LCP_DB_PATH", "./var/memory.sqlite3"))

    # Embeddings
    embedding_backend: EmbeddingBackend = os.getenv("EMBEDDING_BACKEND", "hash")  # type: ignore[assignment]
    embedding_dim: int = int(os.getenv("LCP_EMBED_DIM", "128"))
    embedding_gguf_path: str | None = os.getenv("LCP_EMBED_GGUF_PATH")
    sentence_transformer_model: str = os.getenv("LCP_SENTENCE_TRANSFORMER_MODEL", "all-MiniLM-L6-v2")

    # llama.cpp shared params (generation + optional embed GGUF)
    llama_gguf_path: str | None = os.getenv("LLAMA_GGUF_PATH")
    llama_n_ctx: int = int(os.getenv("LCP_LLAMA_N_CTX", "2048"))
    llama_n_threads: int = int(os.getenv("LCP_LLAMA_N_THREADS", "4"))

    # CRP budget (defaults preserve Phase-2 behavior; tune down for tighter latency cost)
    crp_max_atoms: int = int(os.getenv("LCP_CRP_MAX_ATOMS", "64"))
    crp_max_bytes: int = int(os.getenv("LCP_CRP_MAX_BYTES", "4096"))

    # Vector index (optional)
    vector_index_backend: VectorBackend = os.getenv("LCP_VECTOR_BACKEND", "none")  # type: ignore[assignment]
    vector_index_rebuild_on_start: bool = os.getenv("LCP_VECTOR_REBUILD", "0") in {"1", "true", "True"}

    # Routing / LLM escalation (optional GGUF paths)
    llm_small_gguf: str | None = os.getenv("LCP_LLM_SMALL_GGUF")
    llm_medium_gguf: str | None = os.getenv("LCP_LLM_MEDIUM_GGUF")
    llm_large_gguf: str | None = os.getenv("LCP_LLM_LARGE_GGUF")
    llm_enable: bool = os.getenv("LCP_LLM_ENABLE", "0") in {"1", "true", "True"}
    llm_max_tokens: int = int(os.getenv("LCP_LLM_MAX_TOKENS", "128"))
    llm_timeout_sec: float = float(os.getenv("LCP_LLM_TIMEOUT_SEC", "60"))
    llm_temperature: float = float(os.getenv("LCP_LLM_TEMPERATURE", "0.15"))
    llm_circuit_fail_threshold: int = int(os.getenv("LCP_LLM_CIRCUIT_FAIL_THRESHOLD", "3"))
    llm_circuit_cooldown_sec: float = float(os.getenv("LCP_LLM_CIRCUIT_COOLDOWN_SEC", "120"))
    llm_max_calls_per_session: int = int(os.getenv("LCP_LLM_MAX_CALLS", "500"))

    external_api_enabled: bool = os.getenv("LCP_EXTERNAL_API", "0") in {"1", "true", "True"}
    external_api_url: str | None = os.getenv("LCP_EXTERNAL_API_URL")
    confidence_floor: float = float(os.getenv("LCP_CONFIDENCE_FLOOR", "0.45"))
    confidence_medium: float = float(os.getenv("LCP_CONFIDENCE_MEDIUM", "0.30"))
    confidence_large: float = float(os.getenv("LCP_CONFIDENCE_LARGE", "0.18"))

    # DAG parallel scheduling
    dag_use_parallel_graph: bool = os.getenv("LCP_DAG_PARALLEL", "0") in {"1", "true", "True"}
    dag_adaptive_parallel: bool = os.getenv("LCP_DAG_ADAPTIVE", "0") in {"1", "true", "True"}
    dag_max_concurrent: int = int(os.getenv("LCP_DAG_MAX_CONCURRENT", "8"))

    # CRP runtime (Phase 4)
    crp_exec_cache_schema: str = os.getenv("LCP_CRP_EXEC_CACHE_SCHEMA", "1")
    crp_cache_enabled: bool = os.getenv("LCP_CRP_CACHE", "1") not in {"0", "false", "False"}
    crp_cache_ttl_sec: float = float(os.getenv("LCP_CRP_CACHE_TTL", "3600"))
    crp_cache_max_entries: int = int(os.getenv("LCP_CRP_CACHE_MAX", "10000"))
    crp_validate_isa: bool = os.getenv("LCP_CRP_ISA_VALIDATE", "0") in {"1", "true", "True"}
    strict_symbolic_mode: bool = os.getenv("LCP_STRICT_SYMBOLIC", "0") in {"1", "true", "True"}
    crp_learning_rewrite: bool = os.getenv("LCP_CRP_LEARNING_REWRITE", "0") in {"1", "true", "True"}
    autotune_hints: bool = os.getenv("LCP_AUTOTUNE_HINTS", "1") not in {"0", "false", "False"}

    # Performance advisory targets (metrics only; defaults align with design goals)
    perf_target_bytes_per_message: int = int(os.getenv("LCP_PERF_TARGET_MSG_BYTES", "2048"))
    perf_target_atoms_per_message: int = int(os.getenv("LCP_PERF_TARGET_ATOMS", "20"))
    perf_target_llm_task_fraction: float = float(os.getenv("LCP_PERF_TARGET_LLM_FRACTION", "0.05"))

    # Ollama (legacy / optional)
    ollama_model: str | None = os.getenv("LCP_OLLAMA_MODEL")
    ollama_host: str | None = os.getenv("OLLAMA_HOST")

    # Cost control / safety
    max_memory_items: int = int(os.getenv("LCP_MAX_MEMORY_ITEMS", "20000"))
    prune_target_items: int = int(os.getenv("LCP_PRUNE_TARGET_ITEMS", "15000"))
    semantic_top_k: int = int(os.getenv("LCP_TOP_K", "8"))

    # Modes
    latent_mode_default: bool = os.getenv("LCP_LATENT_DEFAULT", "1") not in {"0", "false", "False"}
    latent_only: bool = os.getenv("LCP_LATENT_ONLY", "0") in {"1", "true", "True"}
    trace_enabled: bool = os.getenv("LCP_TRACE", "0") in {"1", "true", "True"}

    # CRP virtual machine (Phase 5)
    use_vm: bool = os.getenv("LCP_USE_VM", "0") in {"1", "true", "True"}
    vm_max_instructions: int = int(os.getenv("LCP_VM_MAX_INSTRUCTIONS", "4096"))
    vm_timeout_sec: float = float(os.getenv("LCP_VM_TIMEOUT_SEC", "5"))
    vm_max_memory_estimate: int = int(os.getenv("LCP_VM_MAX_MEMORY_ESTIMATE", "2000000"))
    vm_trace_register_sample_interval: int = int(os.getenv("LCP_VM_TRACE_REG_SAMPLE", "0"))
    vm_bytecode_cache_enabled: bool = os.getenv("LCP_VM_L2_CACHE", "1") not in {"0", "false", "False"}
    vm_jit_enable: bool = os.getenv("LCP_VM_JIT_ENABLE", "0") in {"1", "true", "True"}
    vm_hot_threshold: int = int(os.getenv("LCP_VM_HOT_THRESHOLD", "5"))
    vm_hot_top_percent: float = float(os.getenv("LCP_VM_HOT_TOP_PERCENT", "10"))
    vm_register_mode: str = os.getenv("LCP_VM_REGISTER_MODE", "dict")
    vm_trace_sample_rate: float = float(os.getenv("LCP_VM_TRACE_SAMPLE_RATE", "0"))
    vm_parallel_enable: bool = os.getenv("LCP_VM_PARALLEL", "0") in {"1", "true", "True"}
    vm_cache_include_context: bool = os.getenv("LCP_VM_CACHE_CONTEXT", "0") in {"1", "true", "True"}

    # Distributed CRP runtime (Phase 7) — opt-in
    distributed_enable: bool = os.getenv("LCP_DISTRIBUTED_ENABLE", "0") in {"1", "true", "True"}
    distributed_mode: str = os.getenv("LCP_DISTRIBUTED_MODE", "local")
    distributed_workers: int = int(os.getenv("LCP_DISTRIBUTED_WORKERS", "2"))
    distributed_heartbeat_sec: float = float(os.getenv("LCP_DISTRIBUTED_HEARTBEAT_SEC", "15"))
    distributed_lease_sec: float = float(os.getenv("LCP_DISTRIBUTED_LEASE_SEC", "30"))
    distributed_max_retries: int = int(os.getenv("LCP_DISTRIBUTED_MAX_RETRIES", "2"))
    distributed_cache_directory: str | None = os.getenv("LCP_DISTRIBUTED_CACHE_DIRECTORY")
    distributed_route_warm_cache: bool = os.getenv("LCP_DISTRIBUTED_ROUTE_WARM_CACHE", "0") in {
        "1",
        "true",
        "True",
    }
    distributed_trace: bool = os.getenv("LCP_DISTRIBUTED_TRACE", "0") in {"1", "true", "True"}
    distributed_tcp_host: str = os.getenv("LCP_DISTRIBUTED_TCP_HOST", "127.0.0.1")
    distributed_tcp_port: int = int(os.getenv("LCP_DISTRIBUTED_TCP_PORT", "9753"))
    # Comma-separated worker_id@host:port (coordinator connects to remote TCP workers).
    distributed_tcp_endpoints: str | None = os.getenv("LCP_DISTRIBUTED_TCP_ENDPOINTS")
    distributed_network_typed_payload: bool = os.getenv("LCP_DIST_NETWORK_TYPED_PAYLOAD", "0") in {
        "1",
        "true",
        "True",
    }
    distributed_typed_merge: bool = os.getenv("LCP_DISTRIBUTED_TYPED_MERGE", "0") in {"1", "true", "True"}
    distributed_draining_workers: tuple[str, ...] = tuple(
        sorted([x.strip() for x in os.getenv("LCP_DISTRIBUTED_DRAIN_WORKERS", "").split(",") if x.strip()])
    )
    distributed_cluster_snapshot_path: str | None = os.getenv("LCP_DISTRIBUTED_CLUSTER_SNAPSHOT_PATH")
    distributed_binary_protocol: bool = os.getenv("LCP_DISTRIBUTED_BINARY_PROTOCOL", "0") in {"1", "true", "True"}

    # Phase 12 — durability / control-plane journal (opt-in)
    distributed_journal_path: str | None = os.getenv("LCP_DISTRIBUTED_JOURNAL_PATH")
    distributed_journal_fsync: bool = os.getenv("LCP_DISTRIBUTED_JOURNAL_FSYNC", "0") in {"1", "true", "True"}
    distributed_snapshot_interval: int = int(os.getenv("LCP_DISTRIBUTED_SNAPSHOT_INTERVAL", "0"))  # records; 0 disables
    distributed_coordinator_id: str = os.getenv("LCP_DISTRIBUTED_COORDINATOR_ID", "coord0")
    distributed_coordinator_role: str = os.getenv("LCP_DISTRIBUTED_COORDINATOR_ROLE", "leader")
    distributed_recover_on_start: bool = os.getenv("LCP_DISTRIBUTED_RECOVER_ON_START", "0") in {"1", "true", "True"}
    distributed_leader_epoch: int = int(os.getenv("LCP_DISTRIBUTED_LEADER_EPOCH", "0"))
    distributed_assignment_dedupe: bool = os.getenv("LCP_DISTRIBUTED_ASSIGNMENT_DEDUPE", "1") not in {
        "0",
        "false",
        "False",
    }

    # Phase 13 — real JIT specialization (opt-in)
    vm_jit_real_enable: bool = os.getenv("LCP_VM_JIT_REAL_ENABLE", "0") in {"1", "true", "True"}
    vm_jit_verify: bool = os.getenv("LCP_VM_JIT_VERIFY", "0") in {"1", "true", "True"}
    vm_jit_verify_samples: int = int(os.getenv("LCP_VM_JIT_VERIFY_SAMPLES", "2"))
    vm_jit_promotion_count: int = int(os.getenv("LCP_VM_JIT_PROMOTION_COUNT", "8"))
    vm_jit_promotion_latency_ms: float = float(os.getenv("LCP_VM_JIT_PROMOTION_LATENCY_MS", "0"))
    vm_jit_persist_metadata: bool = os.getenv("LCP_VM_JIT_PERSIST_METADATA", "0") in {"1", "true", "True"}
    distributed_route_jit_hot: bool = os.getenv("LCP_DISTRIBUTED_ROUTE_JIT_HOT", "0") in {"1", "true", "True"}
    vm_typed_register_fastpath: bool = os.getenv("LCP_VM_TYPED_REG_FASTPATH", "0") in {"1", "true", "True"}

    # Phase 14 — speculation + adaptive replanning (opt-in)
    speculation_enable: bool = os.getenv("LCP_SPECULATION_ENABLE", "0") in {"1", "true", "True"}
    speculation_max_branches: int = int(os.getenv("LCP_SPECULATION_MAX_BRANCHES", "2"))
    speculation_max_concurrent: int = int(os.getenv("LCP_SPECULATION_MAX_CONCURRENT", "2"))
    speculation_budget_ms: int = int(os.getenv("LCP_SPECULATION_BUDGET_MS", "250"))
    speculation_branch_prob_threshold: float = float(os.getenv("LCP_SPECULATION_BRANCH_PROB_THRESHOLD", "0.25"))
    speculation_replan_max: int = int(os.getenv("LCP_SPECULATION_REPLAN_MAX", "2"))
    speculation_promote_partial: bool = os.getenv("LCP_SPECULATION_PROMOTE_PARTIAL", "0") in {"1", "true", "True"}

    # Phase 15 — effect system (opt-in)
    effects_enable: bool = os.getenv("LCP_EFFECTS_ENABLE", "0") in {"1", "true", "True"}
    effect_log_path: str | None = os.getenv("LCP_EFFECT_LOG_PATH")
    effect_record_reads: bool = os.getenv("LCP_EFFECT_RECORD_READS", "0") in {"1", "true", "True"}
    effect_block_speculative_writes: bool = os.getenv("LCP_EFFECT_BLOCK_SPECULATIVE_WRITES", "1") not in {
        "0",
        "false",
        "False",
    }
    effect_require_idempotency_keys: bool = os.getenv("LCP_EFFECT_REQUIRE_IDEMPOTENCY_KEYS", "1") not in {
        "0",
        "false",
        "False",
    }
    effect_replay_mode: str = os.getenv("LCP_EFFECT_REPLAY_MODE", "record")
    effect_txn_enable: bool = os.getenv("LCP_EFFECT_TXN_ENABLE", "0") in {"1", "true", "True"}

    # Phase 16 — LLM-as-effect (opt-in, safe defaults)
    model_effects_enable: bool = os.getenv("LCP_MODEL_EFFECTS_ENABLE", "0") in {"1", "true", "True"}
    model_effect_cache_enable: bool = os.getenv("LCP_MODEL_EFFECT_CACHE_ENABLE", "0") in {"1", "true", "True"}
    model_effect_cache_path: str | None = os.getenv("LCP_MODEL_EFFECT_CACHE_PATH")
    model_effect_capture_prompts: bool = os.getenv("LCP_MODEL_EFFECT_CAPTURE_PROMPTS", "0") in {"1", "true", "True"}
    model_effect_capture_responses: bool = os.getenv("LCP_MODEL_EFFECT_CAPTURE_RESPONSES", "0") in {"1", "true", "True"}
    model_effect_allow_reexecute: bool = os.getenv("LCP_MODEL_EFFECT_ALLOW_REEXECUTE", "0") in {"1", "true", "True"}
    model_effect_allow_speculation: bool = os.getenv("LCP_MODEL_EFFECT_ALLOW_SPECULATION", "0") in {"1", "true", "True"}
    model_effect_require_recorded_on_replay: bool = os.getenv("LCP_MODEL_EFFECT_REQUIRE_RECORDED_ON_REPLAY", "1") not in {
        "0",
        "false",
        "False",
    }

    # Phase 17 — capability + policy enforcement (opt-in; backward compatible defaults)
    policy_enable: bool = os.getenv("LCP_POLICY_ENABLE", "0") in {"1", "true", "True"}
    policy_log_path: str | None = os.getenv("LCP_POLICY_LOG_PATH")
    policy_default_mode: str = os.getenv("LCP_POLICY_DEFAULT_MODE", "allow")  # allow|deny
    policy_require_approval_for_writes: bool = os.getenv("LCP_POLICY_REQUIRE_APPROVAL_FOR_WRITES", "0") in {
        "1",
        "true",
        "True",
    }
    policy_allow_speculative_model_calls: bool = os.getenv("LCP_POLICY_ALLOW_SPECULATIVE_MODEL_CALLS", "0") in {
        "1",
        "true",
        "True",
    }
    policy_allow_speculative_writes: bool = os.getenv("LCP_POLICY_ALLOW_SPECULATIVE_WRITES", "0") in {
        "1",
        "true",
        "True",
    }
    policy_enforce_on_replay: bool = os.getenv("LCP_POLICY_ENFORCE_ON_REPLAY", "1") not in {"0", "false", "False"}
    approvals_enable: bool = os.getenv("LCP_APPROVALS_ENABLE", "0") in {"1", "true", "True"}

    # Phase 8 — typed registers / bytecode args / work-unit contracts (opt-in)
    vm_typed_registers: bool = os.getenv("LCP_VM_TYPED_REGISTERS", "0") in {"1", "true", "True"}
    vm_bytecode_typed_args: bool = os.getenv("LCP_VM_BYTECODE_TYPED_ARGS", "0") in {"1", "true", "True"}
    vm_bytecode_typed_strict_extra: bool = os.getenv("LCP_VM_BYTECODE_TYPED_STRICT", "1") not in {
        "0",
        "false",
        "False",
    }
    work_unit_typed_contract_host: bool = os.getenv("LCP_WORK_UNIT_TYPED_HOST", "0") in {"1", "true", "True"}
    work_unit_emit_typed_contract: bool = os.getenv("LCP_WORK_UNIT_EMIT_TYPED", "0") in {"1", "true", "True"}
    state_strict_unknown: bool = os.getenv("LCP_STATE_STRICT_UNKNOWN", "0") in {"1", "true", "True"}


def get_settings() -> Settings:
    return Settings()
