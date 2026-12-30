# Copyright (c) 2026 John Beimfohr. All rights reserved.
from __future__ import annotations

import time
from dataclasses import dataclass, field
from typing import Any


@dataclass
class CacheEntry:
    outcome: dict[str, Any]
    state_diff_data: dict[str, Any]  # serialized StateDiff-like dict
    out_atoms_data: list[dict[str, Any]]
    metrics: dict[str, Any]
    created: float
    last_access: float


@dataclass
class CRPCache:
    """
    Execution result cache keyed by fingerprint_stable (or any stable str).
    """

    ttl_sec: float = 3600.0
    max_entries: int = 10_000

    _data: dict[str, CacheEntry] = field(default_factory=dict)
    hits: int = 0
    misses: int = 0

    def get(self, fp: str) -> CacheEntry | None:
        now = time.time()
        e = self._data.get(fp)
        if e is None:
            self.misses += 1
            return None
        if now - e.created > self.ttl_sec:
            del self._data[fp]
            self.misses += 1
            return None
        e.last_access = now
        self.hits += 1
        return e

    def put(
        self,
        fp: str,
        *,
        outcome: dict[str, Any],
        state_diff_data: dict[str, Any],
        out_atoms_data: list[dict[str, Any]],
        metrics: dict[str, Any] | None = None,
    ) -> None:
        now = time.time()
        self._data[fp] = CacheEntry(
            outcome=outcome,
            state_diff_data=state_diff_data,
            out_atoms_data=out_atoms_data,
            metrics=metrics or {},
            created=now,
            last_access=now,
        )
        self._prune_if_needed()

    def _prune_if_needed(self) -> None:
        if len(self._data) <= self.max_entries:
            return
        # Drop oldest by created time until under limit
        items = sorted(self._data.items(), key=lambda x: x[1].created)
        over = len(items) - self.max_entries + max(1, self.max_entries // 10)
        for k, _ in items[:over]:
            del self._data[k]

    def stats(self) -> dict[str, Any]:
        total = self.hits + self.misses
        return {
            "hits": self.hits,
            "hit_count": self.hits,
            "misses": self.misses,
            "hit_rate": (self.hits / total) if total else 0.0,
            "entries": len(self._data),
        }

    def clear(self) -> None:
        self._data.clear()
        self.hits = 0
        self.misses = 0
