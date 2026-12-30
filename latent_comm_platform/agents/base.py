# Copyright (c) 2026 John Beimfohr. All rights reserved.
from __future__ import annotations

from dataclasses import dataclass
from typing import Any, Awaitable, Callable

import numpy as np

from ..crp_cache import CRPCache
from ..crp_budget import CRPBudget
from ..crp_executor import CRPExecutionEngine
from ..crp_learning import CRPLearningStore
from ..vm_bytecode_cache import VMBytecodeCache
from ..vm_profiler import VMProfiler
from ..embeddings.base import EmbeddingProvider
from ..memory import MemoryStore
from ..protocol import AgentMessage, CRPPacket
from ..routing import RoutingPolicy
from ..task_graph import TaskDAG


@dataclass
class AgentContext:
    embedder: EmbeddingProvider
    memory: MemoryStore
    settings: Any
    publish: Callable[[AgentMessage], Awaitable[None]]
    budget: CRPBudget
    router: RoutingPolicy
    learning: CRPLearningStore
    get_task_state: Callable[[str], dict[str, Any]]
    get_dag: Callable[[str], TaskDAG | None]
    graph_advance: Callable[[str, str], Awaitable[None]]
    merge_parallel_branch: Callable[..., Awaitable[None]] | None
    finalize_task: Callable[[str, AgentMessage], Awaitable[None]] | None = None
    crp_engine: CRPExecutionEngine | None = None
    crp_cache: CRPCache | None = None
    suggest_crp_rewrite: Callable[[CRPPacket], Awaitable[CRPPacket | None]] | None = None
    vm_profiler: VMProfiler | None = None
    vm_bytecode_cache: VMBytecodeCache | None = None


@dataclass
class Agent:
    agent_id: str
    ctx: AgentContext

    async def handle(self, msg: AgentMessage) -> None:  # pragma: no cover
        raise NotImplementedError

    def embed_msg(self, msg: AgentMessage) -> np.ndarray:
        if msg.embedding:
            return np.asarray(msg.embedding, dtype=np.float32)
        if msg.crp is not None:
            return self.ctx.embedder.encode_structured(msg.crp.atoms)
        if msg.text:
            return self.ctx.embedder.encode(msg.text)
        return np.zeros(self.ctx.embedder.dim, dtype=np.float32)
