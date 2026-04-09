from __future__ import annotations

import json
from dataclasses import dataclass, field
from pathlib import Path
from typing import Any
import time


@dataclass
class CacheDirectory:
    """
    Coordinator-side metadata: which workers have reported warm bytecode / prefix hints.
    Used for deterministic placement when ``route_warm_cache`` is enabled.
    """

    bytecode_workers: dict[str, list[str]] = field(default_factory=dict)  # hash -> worker ids (sorted)
    prefix_available: dict[str, bool] = field(default_factory=dict)
    # Phase 9: per-worker summaries from registration (bytecode hashes known warm, prefix keys)
    worker_bytecode_sets: dict[str, frozenset[str]] = field(default_factory=dict)
    worker_prefix_keys: dict[str, frozenset[str]] = field(default_factory=dict)
    worker_jit_hot: dict[str, frozenset[str]] = field(default_factory=dict)
    worker_jit_verified: dict[str, frozenset[str]] = field(default_factory=dict)
    worker_jit_plan_fp: dict[str, dict[str, str]] = field(default_factory=dict)  # wid -> {hash: plan_fp}
    worker_cache_versions: dict[str, int] = field(default_factory=dict)
    worker_cache_updated_mono: dict[str, float] = field(default_factory=dict)
    cache_summary_updates: int = 0
    # Phase 12 durability metadata (advisory)
    update_seq: int = 0
    last_merge_source: dict[str, Any] = field(default_factory=dict)  # worker_id -> {seq, version}

    def record_execution(self, bytecode_sha256: str, worker_id: str, *, cache_hit: bool) -> None:
        if not cache_hit:
            return
        lst = self.bytecode_workers.setdefault(bytecode_sha256, [])
        if worker_id not in lst:
            lst.append(worker_id)
            lst.sort()

    def preferred_worker(self, bytecode_sha256: str) -> str | None:
        ids = self.bytecode_workers.get(bytecode_sha256)
        if not ids:
            return None
        return ids[0]

    def update_worker_summary(
        self,
        worker_id: str,
        *,
        bytecode_hashes: list[str] | None = None,
        prefix_keys: list[str] | None = None,
    ) -> None:
        if bytecode_hashes is not None:
            self.worker_bytecode_sets[worker_id] = frozenset(sorted(bytecode_hashes))
        if prefix_keys is not None:
            self.worker_prefix_keys[worker_id] = frozenset(sorted(prefix_keys))

    def merge_cache_summary(
        self,
        worker_id: str,
        *,
        version: int,
        bytecode_hashes: list[str] | None,
        prefix_keys: list[str] | None,
        jit_hot_hashes: list[str] | None = None,
        jit_verified_hashes: list[str] | None = None,
        jit_plan_fps: dict[str, str] | None = None,
        now_mono: float | None = None,
    ) -> bool:
        """
        Merge a worker-advertised cache summary, with monotonically increasing `version`.
        Returns True if applied, False if ignored as stale.
        """

        v = int(version)
        cur = int(self.worker_cache_versions.get(worker_id, 0))
        if v <= cur:
            return False
        if bytecode_hashes is not None:
            self.worker_bytecode_sets[worker_id] = frozenset(sorted(str(x) for x in bytecode_hashes))
        if prefix_keys is not None:
            self.worker_prefix_keys[worker_id] = frozenset(sorted(str(x) for x in prefix_keys))
        if jit_hot_hashes is not None:
            self.worker_jit_hot[worker_id] = frozenset(sorted(str(x) for x in jit_hot_hashes))
        if jit_verified_hashes is not None:
            self.worker_jit_verified[worker_id] = frozenset(sorted(str(x) for x in jit_verified_hashes))
        if jit_plan_fps is not None:
            self.worker_jit_plan_fp[worker_id] = {str(k): str(v) for k, v in sorted(jit_plan_fps.items(), key=lambda x: str(x[0]))}
        self.worker_cache_versions[worker_id] = v
        self.worker_cache_updated_mono[worker_id] = float(time.monotonic() if now_mono is None else now_mono)
        self.cache_summary_updates += 1
        self.update_seq += 1
        self.last_merge_source[str(worker_id)] = {"seq": int(self.update_seq), "version": int(v)}
        return True

    def preferred_worker_rich(
        self,
        bytecode_sha256: str,
        *,
        prefix_key: str | None = None,
        worker_candidates: list[str] | None = None,
    ) -> str | None:
        """
        Prefer workers that advertise bytecode warm cache; optionally prefer those with
        ``prefix_key`` in their prefix set. Deterministic tie-break: lexicographic worker id.
        """

        cands = list(worker_candidates) if worker_candidates is not None else None
        # Score: full cache (8) > prefix (4) > verified jit (3) > jit warm (2). Deterministic tie-break: wid.
        scored: list[tuple[int, str]] = []
        for wid, bset in sorted(self.worker_bytecode_sets.items(), key=lambda x: x[0]):
            if cands is not None and wid not in cands:
                continue
            score = 0
            if bytecode_sha256 in bset:
                score += 8
            if prefix_key and prefix_key in self.worker_prefix_keys.get(wid, frozenset()):
                score += 4
            if bytecode_sha256 in self.worker_jit_verified.get(wid, frozenset()):
                score += 3
            elif bytecode_sha256 in self.worker_jit_hot.get(wid, frozenset()):
                score += 2
            if score > 0:
                scored.append((score, wid))
        if not scored:
            return self.preferred_worker(bytecode_sha256)
        scored.sort(key=lambda x: (-x[0], x[1]))
        return scored[0][1]

    def snapshot(self) -> dict[str, Any]:
        return {
            "bytecode_index_size": len(self.bytecode_workers),
            "prefix_keys": len(self.prefix_available),
            "worker_cache_workers": len(self.worker_bytecode_sets),
            "cache_summary_updates": int(self.cache_summary_updates),
            "jit_verified_workers": len(self.worker_jit_verified),
        }

    def to_json_obj(self) -> dict[str, Any]:
        return {
            "bytecode_workers": {k: list(v) for k, v in sorted(self.bytecode_workers.items(), key=lambda x: x[0])},
            "prefix_available": {k: bool(v) for k, v in sorted(self.prefix_available.items(), key=lambda x: x[0])},
            "worker_bytecode_sets": {k: sorted(v) for k, v in sorted(self.worker_bytecode_sets.items(), key=lambda x: x[0])},
            "worker_prefix_keys": {k: sorted(v) for k, v in sorted(self.worker_prefix_keys.items(), key=lambda x: x[0])},
            "worker_jit_hot": {k: sorted(v) for k, v in sorted(self.worker_jit_hot.items(), key=lambda x: x[0])},
            "worker_jit_verified": {k: sorted(v) for k, v in sorted(self.worker_jit_verified.items(), key=lambda x: x[0])},
            "worker_jit_plan_fp": {k: dict(v) for k, v in sorted(self.worker_jit_plan_fp.items(), key=lambda x: x[0])},
            "worker_cache_versions": {k: int(v) for k, v in sorted(self.worker_cache_versions.items(), key=lambda x: x[0])},
            "update_seq": int(self.update_seq),
            "last_merge_source": {k: dict(v) for k, v in sorted(self.last_merge_source.items(), key=lambda x: x[0])},
        }

    @classmethod
    def from_json_obj(cls, d: dict[str, Any]) -> CacheDirectory:
        cd = cls()
        bw = d.get("bytecode_workers") or {}
        for h, lst in sorted(bw.items(), key=lambda x: str(x[0])):
            cd.bytecode_workers[str(h)] = sorted(str(x) for x in lst)
        pa = d.get("prefix_available") or {}
        for k, v in sorted(pa.items(), key=lambda x: str(x[0])):
            cd.prefix_available[str(k)] = bool(v)
        # Optional Phase 9 fields (ignored if absent)
        for wid, lst in (d.get("worker_bytecode_sets") or {}).items():
            if isinstance(lst, list):
                cd.worker_bytecode_sets[str(wid)] = frozenset(sorted(str(x) for x in lst))
        for wid, lst in (d.get("worker_prefix_keys") or {}).items():
            if isinstance(lst, list):
                cd.worker_prefix_keys[str(wid)] = frozenset(sorted(str(x) for x in lst))
        for wid, lst in (d.get("worker_jit_hot") or {}).items():
            if isinstance(lst, list):
                cd.worker_jit_hot[str(wid)] = frozenset(sorted(str(x) for x in lst))
        for wid, lst in (d.get("worker_jit_verified") or {}).items():
            if isinstance(lst, list):
                cd.worker_jit_verified[str(wid)] = frozenset(sorted(str(x) for x in lst))
        wpf = d.get("worker_jit_plan_fp") or {}
        if isinstance(wpf, dict):
            for wid, mp in sorted(wpf.items(), key=lambda x: str(x[0])):
                if isinstance(mp, dict):
                    cd.worker_jit_plan_fp[str(wid)] = {str(k): str(v) for k, v in sorted(mp.items(), key=lambda x: str(x[0]))}
        for wid, v in (d.get("worker_cache_versions") or {}).items():
            try:
                cd.worker_cache_versions[str(wid)] = int(v)
            except Exception:
                cd.worker_cache_versions[str(wid)] = 0
        try:
            cd.update_seq = int(d.get("update_seq", 0) or 0)
        except Exception:
            cd.update_seq = 0
        lms = d.get("last_merge_source") or {}
        if isinstance(lms, dict):
            for wid, v in sorted(lms.items(), key=lambda x: str(x[0])):
                if isinstance(v, dict):
                    cd.last_merge_source[str(wid)] = dict(v)
        return cd

    def save_path(self, path: Path) -> None:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(json.dumps(self.to_json_obj(), sort_keys=True), encoding="utf-8")

    @classmethod
    def load_path(cls, path: Path) -> CacheDirectory | None:
        if not path.is_file():
            return None
        raw = json.loads(path.read_text(encoding="utf-8"))
        if not isinstance(raw, dict):
            return CacheDirectory()
        return cls.from_json_obj(raw)
