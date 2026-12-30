# Copyright (c) 2026 John Beimfohr. All rights reserved.
from __future__ import annotations

import hashlib
import time
from dataclasses import dataclass, field
from typing import Any

from .crp_executor import ExecutionResult
from .protocol import CRPAtom, CRPOp, StateDiff


@dataclass
class VMPartialState:
    """Checkpoint after executing a bytecode prefix (before EVAL)."""

    acc_atoms_data: list[dict[str, Any]]
    registers: dict[str, Any]
    atoms_applied: list[dict[str, Any]]


@dataclass
class VMFullCacheEntry:
    handled: bool
    outcome: dict[str, Any]
    state_diff_data: dict[str, Any]
    out_atoms_data: list[dict[str, Any]]
    metrics: dict[str, Any]
    trace_summary: dict[str, Any] | None
    created: float
    last_access: float


@dataclass
class VMBytecodeCache:
    """
    Optional second-level cache for VM runs: full results and prefix checkpoints.
    Keys are SHA-256 hex strings built by the caller.
    """

    ttl_sec: float = 3600.0
    max_entries: int = 5000

    _full: dict[str, VMFullCacheEntry] = field(default_factory=dict)
    _prefix: dict[str, VMPartialState] = field(default_factory=dict)
    hits_full: int = 0
    misses_full: int = 0
    hits_prefix: int = 0
    misses_prefix: int = 0

    def full_key(
        self,
        *,
        schema_version: str,
        bytecode_sha256_hex: str,
        task_id: str,
        context_signature: str | None,
    ) -> str:
        p = f"{schema_version}|vmfull|{bytecode_sha256_hex}|{task_id}"
        if context_signature:
            p += f"|{context_signature}"
        return hashlib.sha256(p.encode("utf-8")).hexdigest()

    def prefix_key(
        self,
        *,
        schema_version: str,
        prefix_raw_sha256: str,
        context_signature: str | None,
    ) -> str:
        p = f"{schema_version}|vmprefix|{prefix_raw_sha256}"
        if context_signature:
            p += f"|{context_signature}"
        return hashlib.sha256(p.encode("utf-8")).hexdigest()

    def get_full(self, key: str) -> VMFullCacheEntry | None:
        now = time.time()
        e = self._full.get(key)
        if e is None:
            self.misses_full += 1
            return None
        if now - e.created > self.ttl_sec:
            del self._full[key]
            self.misses_full += 1
            return None
        e.last_access = now
        self.hits_full += 1
        return e

    def put_full(
        self,
        key: str,
        *,
        er: ExecutionResult,
        trace_summary: dict[str, Any] | None,
        extra_metrics: dict[str, Any] | None = None,
    ) -> None:
        now = time.time()
        m = {"handler": er.handler_key, **(extra_metrics or {})}
        self._full[key] = VMFullCacheEntry(
            handled=er.handled,
            outcome=dict(er.outcome),
            state_diff_data=er.state_diff.model_dump(),
            out_atoms_data=[{"op": a.op.value, "args": a.args, "w": a.w} for a in er.out_atoms],
            metrics=m,
            trace_summary=trace_summary,
            created=now,
            last_access=now,
        )
        self._prune_if_needed()

    def execution_result_from_full(self, e: VMFullCacheEntry) -> ExecutionResult:
        out_atoms = [
            CRPAtom(op=CRPOp(d["op"]), args=dict(d["args"]), w=float(d.get("w", 1.0)))
            for d in e.out_atoms_data
        ]
        return ExecutionResult(
            handled=e.handled,
            outcome=dict(e.outcome),
            state_diff=StateDiff(**e.state_diff_data),
            out_atoms=out_atoms,
            need_llm=bool(e.outcome.get("need_llm", False)),
            handler_key=e.outcome.get("handler_key"),
        )

    def get_prefix(self, key: str) -> VMPartialState | None:
        st = self._prefix.get(key)
        if st is None:
            self.misses_prefix += 1
            return None
        self.hits_prefix += 1
        return st

    def put_prefix(self, key: str, state: VMPartialState) -> None:
        self._prefix[key] = state
        self._prune_prefix_if_needed()

    def _prune_if_needed(self) -> None:
        if len(self._full) <= self.max_entries:
            return
        items = sorted(self._full.items(), key=lambda x: x[1].created)
        over = len(items) - self.max_entries + max(1, self.max_entries // 10)
        for k, _ in items[:over]:
            del self._full[k]

    def _prune_prefix_if_needed(self) -> None:
        if len(self._prefix) <= self.max_entries * 2:
            return
        keys = list(self._prefix.keys())[: max(1, len(self._prefix) // 10)]
        for k in keys:
            self._prefix.pop(k, None)

    def stats(self) -> dict[str, Any]:
        return {
            "full_entries": len(self._full),
            "prefix_entries": len(self._prefix),
            "hits_full": self.hits_full,
            "misses_full": self.misses_full,
            "hits_prefix": self.hits_prefix,
            "misses_prefix": self.misses_prefix,
        }
