## Multi-Agent LLM Communication Platform (Latent/Structured-First)

This codebase implements an **event-driven multi-agent platform** where agents communicate using **structured messages**, **embeddings**, and a **Compressed Reasoning Protocol (CRP)** rather than verbose natural language.

### Key properties
- **Local-first**: optimized for CPU-only laptops/desktops.
- **Token minimization**: messages carry **CRP + vectors + diffs**, not chat logs.
- **Deterministic first**: heuristic planning/critique before any LLM call.
- **Persistent memory**: SQLite storage with semantic retrieval and pruning.
- **Modular agents**: Planner / Executor / Critic / Memory Manager.

### Quickstart (Windows / PowerShell)
Create a venv and install:

```bash
python -m venv .venv
.\.venv\Scripts\Activate.ps1
python -m pip install -U pip
pip install -e ".[dev]"
```

Initialize memory + run the API:

```bash
python -m latent_comm_platform.init_db
uvicorn latent_comm_platform.api.main:app --host 127.0.0.1 --port 8080
```

Run the CLI demo workflow (no external models required):

```bash
python -m latent_comm_platform.cli demo "build a fastapi endpoint for health"
```

### Local model setup (GGUF)
This platform can use local inference when available. Two supported approaches:

- **Option A (recommended for simplicity): Ollama**
  - Install Ollama and pull a small model.
  - The platform will use it if `OLLAMA_HOST` is set and the model is configured.

- **Option B: llama.cpp / GGUF**
  - Install `llama-cpp-python` (CPU wheels availability varies on Windows).
  - Set `LLAMA_GGUF_PATH` to a local `.gguf` file.

If no local model is configured, the system runs in **deterministic + latent mode** and uses a **stub LLM** for demo.

### Concepts
- **CRP (Compressed Reasoning Protocol)**: a compact symbolic payload (opcodes + args) representing intent/plan/results.
- **Latent communication mode**: agents exchange **CRP + embeddings + state diffs**. Natural language is only produced at the edge (human I/O).

### Phase 2: high-efficiency latent intelligence
- **Embeddings**: `EMBEDDING_BACKEND=hash|gguf|transformer` (`LCP_EMBED_GGUF_PATH`, `LCP_SENTENCE_TRANSFORMER_MODEL`).
- **CRP compiler**: `crp_compiler.compile_nl_to_crp` / `explain_crp_minimal` (deterministic NL→atoms at the boundary only).
- **Opcode budget**: `LCP_CRP_MAX_ATOMS`, `LCP_CRP_MAX_BYTES` with automatic pruning via `crp_budget.CRPBudget`.
- **Vector index**: `LCP_VECTOR_BACKEND=none|faiss|hnswlib` (optional extras: `.[vector-faiss]` / `.[vector-hnsw]`). SQLite remains source-of-truth; `LCP_VECTOR_REBUILD=1` rebuilds the ANN from stored vectors on startup.
- **LLM adapter**: `llama_cpp`-based `LlamaCppGenerator`; tier paths `LCP_LLM_SMALL_GGUF`, `LCP_LLM_MEDIUM_GGUF`, `LCP_LLM_LARGE_GGUF` (optional; not required for core flow).
- **Routing**: confidence → tier (`small`→`medium`→`large`→`external`) via `RoutingPolicy`; `LCP_CONFIDENCE_*` thresholds.
- **State diffs**: `StateDiff` uses `added` / `updated` / `removed` (legacy `add`/`remove` still accepted).
- **Task graph**: `TaskDAG` tracks node completion (`plan`→`execute`→`critique`→`memory`).
- **CRP learning**: `crp_patterns` table + `CRPLearningStore` for opcode-sequence outcomes.
- **Metrics**: `TaskMetrics` (bytes / atoms / latency); exposed on `GET /health` and `GET /tasks/{id}`.
- **Latent-only**: `LCP_LATENT_ONLY=1` forces no natural language on internal/edge messages (`text=None`); goals are hashed (`goal_fp`) and compiled to CRP at ingress.

### Phase 3: production hardening
- **Stable CRP fingerprint**: `CRPPacket.fingerprint_stable(intent, task_id, state_diff)` — SHA-256, order-independent atoms, deterministic args + diff (`crp_serialize.py`). Legacy `fingerprint()` retained.
- **LLM translator path**: `LCP_LLM_ENABLE=1` + GGUF tiers; `crp_llm_bridge.crp_to_prompt` / `normalize_llm_response_to_crp`; compiler fallback; limits: `LCP_LLM_MAX_TOKENS`, `LCP_LLM_TIMEOUT_SEC`, circuit breaker (`LCP_LLM_CIRCUIT_*`, `LCP_LLM_MAX_CALLS`). Runs on `memory_manager` when `meta["need_llm"]` before persistence.
- **Parallel DAG**: `LCP_DAG_PARALLEL=1` uses `TaskDAG.parallel_two_branches`; `dag_scheduler` + `asyncio.gather` fan-out with `LCP_DAG_MAX_CONCURRENT`; join coordination in orchestrator; per-branch failure isolation.
- **Performance advisories**: metrics vs `LCP_PERF_TARGET_*` (bytes/atoms/LLM fraction).

### Phase 4: CRP execution runtime (verify + observe)

- **CRP ISA**: `crp_isa.py` validates opcodes; `LCP_STRICT_SYMBOLIC=1` tightens string args to symbolic tokens (see below).
- **Execution engine**: `crp_executor.py` maps `ACTION`+`TARGET` pairs to handlers; results can be cached by a versioned fingerprint (`LCP_CRP_EXEC_CACHE_SCHEMA`).
- **Cache**: `crp_cache.py` — keys are `SHA-256(schema_version | fingerprint_stable_hex)` so bumping the schema invalidates stale entries when execution semantics change.
- **Trace**: `LCP_TRACE=1` emits structured **JSON lines** on stderr (`crp_before_optimize`, `crp_after_optimize`, `crp_cache_lookup`, `dag_schedule_decision`, `dag_fanout`, `llm_invocation_decision`, `llm_invoke`).
- **Tests**: `tests/test_crp_runtime_integration.py`, `test_crp_cache_behavior.py`, `test_dag_adaptive_parallel.py`, `test_crp_trace.py`.

### Phase 5: CRP virtual machine (CRP-VM)

- **Bytecode**: `crp_bytecode.py` — deterministic binary encoding of CRP atoms plus a synthetic `EVAL_DISPATCH` barrier; `compile_atoms_to_bytecode` / `decode_bytecode` (round-trip). Optimization passes: adjacent duplicate removal, constraint run merge, repeated `CONSTRAINT`/`NUM` folding (`compile_atoms_to_bytecode_optimized`).
- **VM**: `crp_vm.py` — `CRPVM` with `registers`, `stack`, instruction pointer, `working_state`, and `instruction_trace`. Execution walks bytecode, accumulates atoms, then dispatches through the existing `CRPExecutionEngine` so handler behavior matches the non-VM path.
- **Cache**: With `LCP_USE_VM=1`, executor cache keys use `execution_cache_fingerprint_vm` (SHA-256 over `schema | vm | bytecode_sha256 | task_id`).
- **Sandbox**: `LCP_VM_MAX_INSTRUCTIONS`, `LCP_VM_TIMEOUT_SEC`, `LCP_VM_MAX_MEMORY_ESTIMATE` cap VM runs.
- **Trace**: When `LCP_TRACE=1`, emits `crp_bytecode` and per-instruction `vm_instruction` events; optional register snapshots via `LCP_VM_TRACE_REG_SAMPLE` (every *n* instructions) or probabilistic sampling via `LCP_VM_TRACE_SAMPLE_RATE` (deterministic hash-based).
- **L2 cache + prefix**: `VMBytecodeCache` (orchestrator when `LCP_USE_VM=1`) stores full handled results and prefix checkpoints before `EVAL_DISPATCH` for faster replay; keys can include `execution_context_signature` when `LCP_VM_CACHE_CONTEXT=1`.
- **Profiler / JIT**: `VMProfiler` tracks hot bytecode hashes; with `LCP_VM_JIT_ENABLE=1`, a deterministic closure (`compile_bytecode_to_fn`) bypasses the VM loop after warmup (same `ExecutionResult` as decode→`engine.execute`).
- **Registers**: `LCP_VM_REGISTER_MODE=array|dict` — array uses fixed slots for `ACTION`/`TARGET`/`INTENT` alongside dict mirrors for tracing.
- **Fusion**: optimizer can fuse adjacent `ACTION`+`TARGET` into opcode `0x8001` (expanded losslessly in `decode_bytecode`).
- **Parallel (safe)**: `LCP_VM_PARALLEL=1` runs consecutive `ENTITY`/`CONSTRAINT` instruction groups via a small thread pool (order-preserving).
- **Benchmarks**: `python benchmarks/benchmark_vm.py`.
- **Tests**: `tests/test_crp_bytecode.py`, `tests/test_crp_vm.py`, `tests/test_vm_perf.py`.

#### Environment variables (runtime)

| Variable | Description | Default |
|----------|-------------|---------|
| `LCP_CRP_CACHE` | Enable fingerprint execution cache | `1` (enabled; set `0` to disable) |
| `LCP_CRP_CACHE_TTL` | Cache entry TTL (seconds) | `3600` |
| `LCP_CRP_EXEC_CACHE_SCHEMA` | Bump to invalidate all execution-cache entries when CRP semantics change | `1` |
| `LCP_DAG_PARALLEL` | Use fixed parallel two-branch DAG | `0` |
| `LCP_DAG_ADAPTIVE` | Choose parallel vs sequential DAG from `ParallelPolicy` | `0` |
| `LCP_DAG_MAX_CONCURRENT` | Semaphore limit for parallel fan-out | `8` |
| `LCP_STRICT_SYMBOLIC` | Enforce short symbolic CRP args (ISA strict mode) | `0` |
| `LCP_LATENT_ONLY` | Disallow natural language on `AgentMessage.text` | `0` |
| `LCP_LLM_ENABLE` | Allow local LLM translation on memory path | `0` |
| `LCP_LLM_MAX_CALLS` | Max LLM calls per orchestrator session | `500` |
| `LCP_LLM_TIMEOUT_SEC` | Per-call LLM timeout | `60` |
| `LCP_PERF_TARGET_LLM_FRACTION` | Advisory: target LLM calls per task (metrics) | `0.05` |
| `EMBEDDING_BACKEND` | `hash` \| `gguf` \| `transformer` | `hash` |
| `LCP_VECTOR_BACKEND` | `none` \| `faiss` \| `hnswlib` | `none` |
| `LCP_TRACE` | JSON-line debug trace on stderr | `0` |
| `LCP_USE_VM` | Run executor via CRP-VM + bytecode cache keys | `0` |
| `LCP_VM_MAX_INSTRUCTIONS` | Max bytecode instructions per VM run | `4096` |
| `LCP_VM_TIMEOUT_SEC` | Wall-clock timeout for one VM run | `5` |
| `LCP_VM_MAX_MEMORY_ESTIMATE` | Rough memory budget (bytes estimate) for VM state | `2000000` |
| `LCP_VM_TRACE_REG_SAMPLE` | If >0, include full `registers` in `vm_instruction` trace every *n* steps | `0` |
| `LCP_VM_TRACE_SAMPLE_RATE` | 0–1: deterministic subsampling of `vm_instruction` JSON lines | `0` |
| `LCP_VM_L2_CACHE` | Enable in-process VM bytecode L2 + prefix cache | `1` |
| `LCP_VM_JIT_ENABLE` | After warmup, run hot bytecode via JIT closure | `0` |
| `LCP_VM_HOT_THRESHOLD` | Minimum executions before treating a hash as “hot” (bypassed by top-% rule) | `5` |
| `LCP_VM_HOT_TOP_PERCENT` | Percentile of hottest hashes considered hot | `10` |
| `LCP_VM_REGISTER_MODE` | `dict` or `array` register backing | `dict` |
| `LCP_VM_PARALLEL` | Safe parallel decode for `ENTITY`/`CONSTRAINT` runs | `0` |
| `LCP_VM_CACHE_CONTEXT` | Include execution-context signature in VM + L1 cache keys | `0` |

### TCP worker mode
TCP distributed mode is **opt-in** and keeps **local mode** as the default. In TCP mode, the orchestrator acts as a coordinator and connects to pre-started TCP worker servers.

Example (localhost, two workers):

- **Worker 1**: `127.0.0.1:9753`
- **Worker 2**: `127.0.0.1:9754`

Start workers first (in separate processes) using `TCPWorkerServer` bound to their ports, then start the orchestrator with:

```bash
$env:LCP_DISTRIBUTED_ENABLE="1"
$env:LCP_DISTRIBUTED_MODE="tcp"
$env:LCP_DISTRIBUTED_TCP_ENDPOINTS="w0@127.0.0.1:9753,w1@127.0.0.1:9754"
```

Notes:
- **Workers must be started before the orchestrator** (the coordinator connects out).
- **TCP mode is opt-in**; leaving `LCP_DISTRIBUTED_MODE` unset keeps the default local distributed runtime when enabled.

### Phase 10: cluster control plane (membership + cache sync)
When TCP mode is enabled, the coordinator maintains an explicit control-plane view over time:

- **Membership states**: workers move through `joining → active → draining/offline` (or `rejected` on deterministic handshake failure).
- **Registration handshake**: workers send a formal hello containing schema bundle, capabilities, cache summary digest, and transport version; the coordinator replies with accept/reject plus heartbeat/lease parameters.
- **Cache summary synchronization**: workers can periodically publish cache summaries (bytecode hashes, prefix keys, optional JIT-hot hashes). The coordinator merges these into a live cache directory and routing prefers:
  - full cache hit → prefix cache → JIT warm → deterministic fallback placement.
- **Draining mode**: configure workers to drain via `LCP_DISTRIBUTED_DRAIN_WORKERS="w1,w2"` (no new work assigned; in-flight work completes).
- **Advisory snapshot restore**: optionally set `LCP_DISTRIBUTED_CLUSTER_SNAPSHOT_PATH` to persist/restore routing hints across coordinator restarts; restored members remain **offline** until a fresh handshake/heartbeat.

### Phase 12: durability (journal + snapshot) and leader/standby
Durability is **opt-in** and designed for small clusters (single-writer, deterministic recovery; not Raft).

- **Journal**: append-only, checksummed records of control-plane transitions.
  - `LCP_DISTRIBUTED_JOURNAL_PATH` (file path)
  - `LCP_DISTRIBUTED_JOURNAL_FSYNC=1` for safer writes (slower)
- **Runtime snapshot**: advisory snapshot of membership/cache + in-flight leases (never marks work complete on restore).
  - `LCP_DISTRIBUTED_CLUSTER_SNAPSHOT_PATH` can also be used for runtime snapshots (advisory).
  - `LCP_DISTRIBUTED_SNAPSHOT_INTERVAL` (records; `0` disables)
- **Recovery**: `LCP_DISTRIBUTED_RECOVER_ON_START=1` restores snapshot + journal and deterministically requeues expired leases.
- **Leader/standby**: single-writer durability model avoids split-brain in practice.
  - `LCP_DISTRIBUTED_COORDINATOR_ROLE=leader|standby`
  - `LCP_DISTRIBUTED_COORDINATOR_ID`
  - `LCP_DISTRIBUTED_LEADER_EPOCH`
- **Idempotent assignments**: duplicate delivery is harmless when enabled.
  - `LCP_DISTRIBUTED_ASSIGNMENT_DEDUPE=1`

### Phase 14: speculative execution + adaptive replanning
Speculation is **opt-in** and bounded. The runtime can execute likely future branches in parallel and then **commit exactly one** deterministically, discarding the rest (discarded work never affects global state).

- **Determinism**: branch creation/selection uses only stable hashes of `(task_id, parent_node_id, plan_fp)`; replay yields identical decisions.
- **Auditability**: trace emits branch lifecycle events and replan triggers when `LCP_TRACE=1`.

Config:
- `LCP_SPECULATION_ENABLE=1`
- `LCP_SPECULATION_MAX_BRANCHES`
- `LCP_SPECULATION_MAX_CONCURRENT`
- `LCP_SPECULATION_BUDGET_MS`
- `LCP_SPECULATION_BRANCH_PROB_THRESHOLD`

### Phase 15: effect system + transactional side-effect safety
The effect system is **opt-in** and makes side effects explicit so replay/speculation/distributed retries remain safe and auditable.

- **Effect kinds**: `PURE`, `READ_EXTERNAL`, `WRITE_EXTERNAL`, `NETWORK_CALL`, `MODEL_CALL`, `TIME_READ`, `RANDOM_READ`, `STATEFUL_TOOL`
- **Replay policies**: record-and-replay vs reexecute vs forbidden-on-replay (no hidden nondeterminism during replay)
- **Speculation safety**: when enabled, speculative **external writes are blocked** by default and trigger deterministic replanning instead of leaking side effects.
- **Effect log**: append-only effect event history for audit and replay decisions.

Config:
- `LCP_EFFECTS_ENABLE=1`
- `LCP_EFFECT_LOG_PATH=...`
- `LCP_EFFECT_RECORD_READS=1`
- `LCP_EFFECT_BLOCK_SPECULATIVE_WRITES=1`
- `LCP_EFFECT_REQUIRE_IDEMPOTENCY_KEYS=1`
- `LCP_EFFECT_REPLAY_MODE=record|replay|strict`
- `LCP_EFFECT_TXN_ENABLE=1`

### Phase 16: explicit LLM-as-effect modeling
When enabled, all model calls are treated as formal `MODEL_CALL` effects with explicit **fingerprints**, **audit events**, and **replay/caching** semantics. This makes LLM usage visible and prevents hidden nondeterminism during replay/recovery.

- **Identity**: model calls are keyed by deterministic fingerprints of inputs (no wall-clock).
- **Replay**: on replay, the runtime prefers recorded/cached outputs; if replay forbids re-execution and no recorded output exists, it fails deterministically.
- **Speculation**: speculative model calls can be allowed or deterministically blocked; blocked calls do not become authoritative.
- **No raw prompt/response by default**: logs always store safe fingerprints; raw capture is opt-in.

Config:
- `LCP_MODEL_EFFECTS_ENABLE=1`
- `LCP_MODEL_EFFECT_CACHE_ENABLE=1`
- `LCP_MODEL_EFFECT_CACHE_PATH=...`
- `LCP_MODEL_EFFECT_CAPTURE_PROMPTS=1` (off by default)
- `LCP_MODEL_EFFECT_CAPTURE_RESPONSES=1` (off by default)
- `LCP_MODEL_EFFECT_ALLOW_REEXECUTE=1` (off by default)
- `LCP_MODEL_EFFECT_ALLOW_SPECULATION=1` (off by default)
- `LCP_MODEL_EFFECT_REQUIRE_RECORDED_ON_REPLAY=0|1` (default `1`)

### Phase 17: capability system + policy enforcement
Phase 17 adds an explicit **capability** and **policy** layer that deterministically governs what the runtime may do (effects, model calls, memory writes, distributed dispatch, speculation, replanning).

- **Capabilities**: structured, composable declarations (kind/target/scope/constraints) with deterministic identity.
- **Policy decisions**: `ALLOW`, `DENY`, `REQUIRE_APPROVAL`, `ALLOW_WITH_CONSTRAINTS` evaluated deterministically with explicit priorities and audit.
- **Approvals (placeholder)**: no UI is provided; approval-required actions remain blocked/auditable and can trigger deterministic replanning.
- **Speculation + replay**: policies can deny actions in speculative or replay modes without leaking side effects.

Config:
- `LCP_POLICY_ENABLE=1`
- `LCP_POLICY_LOG_PATH=...`
- `LCP_POLICY_DEFAULT_MODE=allow|deny`
- `LCP_POLICY_REQUIRE_APPROVAL_FOR_WRITES=1`
- `LCP_POLICY_ALLOW_SPECULATIVE_MODEL_CALLS=1` (off by default)
- `LCP_POLICY_ALLOW_SPECULATIVE_WRITES=1` (off by default)
- `LCP_POLICY_ENFORCE_ON_REPLAY=0|1` (default `1`)
- `LCP_APPROVALS_ENABLE=1` (off by default)

### Phase 18: validation + benchmarking + hardening
Phase 18 focuses on **measuring credibility**: deterministic benchmarks, replay/determinism validation under load, fault-injection coverage, and lightweight regression gates.

Benchmarks (repo root):
- `python benchmarks/benchmark_runtime_end_to_end.py --iters 25`
- `python benchmarks/benchmark_vm_vs_jit_vs_cache.py --iters 15`
- `python benchmarks/benchmark_distributed_execution.py --iters 15`
- `python benchmarks/benchmark_replay_recovery.py --iters 20`

Validation:
- Determinism harness utilities live in `latent_comm_platform/validation/`.
- Fault injection utilities live in `latent_comm_platform/validation/fault_injection.py`.
- Regression gates live in `latent_comm_platform/validation/regression_gates.py`.

What “runtime credibility” means here:
- **Same input ⇒ same output identity** (including branch/policy/effect decisions)
- **Replay behaves deterministically** (no hidden nondeterminism)
- **Injected faults are handled safely** (bounded retries/recovery paths)
- **Performance regressions are gated** (simple numeric thresholds)

#### Minimal working config (CPU-only, deterministic)

```bash
set LCP_LATENT_ONLY=1
set LCP_DAG_ADAPTIVE=1
set LCP_CRP_CACHE=1
set EMBEDDING_BACKEND=hash
set LCP_VECTOR_BACKEND=none
set LCP_LLM_ENABLE=0
```

PowerShell: `$env:LCP_LATENT_ONLY="1"; ...`

#### Strict symbolic mode

When `LCP_STRICT_SYMBOLIC=1`, CRP atom arguments must follow the ISA: enums, short alphanumeric/symbol tokens, bounded phrase fields (e.g. `GOAL.g`), and JSON scalars where allowed. Prose-style sentences and undisciplined long strings are rejected at validation (orchestrator publish path and executor).

#### Latent-only mode

When `LCP_LATENT_ONLY=1`, ingress and internal messages must not carry free-form natural language in `text` (goals are compiled to CRP and identified by `goal_fp`). This keeps the multi-agent loop symbolic and embedding-friendly; use `mode=text` at the API only when this setting is off.

