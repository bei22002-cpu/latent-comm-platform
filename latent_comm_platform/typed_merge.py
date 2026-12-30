# Copyright (c) 2026 John Beimfohr. All rights reserved.
from __future__ import annotations

from enum import Enum
from typing import Any, Callable

from .protocol import StateDiff


class MergeStrategy(str, Enum):
    REPLACE = "replace"
    APPEND = "append"
    MAX = "max"
    MIN = "min"
    SET_UNION = "set_union"
    STABLE_FIRST = "stable_first"
    STABLE_LAST = "stable_last"
    FAIL_ON_CONFLICT = "fail_on_conflict"


class MergeConflictError(ValueError):
    """Raised when merge policy is :class:`MergeStrategy.FAIL_ON_CONFLICT` and values differ."""


MergePolicyFn = Callable[[str, list[Any]], Any]

# Registry: top-level key → strategy (applied to merged branch values in order)
DEFAULT_MERGE_POLICIES: dict[str, MergeStrategy] = {
    "parallel_join": MergeStrategy.STABLE_FIRST,
    "critique": MergeStrategy.STABLE_LAST,
    "goal_fp": MergeStrategy.STABLE_FIRST,
    "mode": MergeStrategy.STABLE_FIRST,
    "dag_schedule": MergeStrategy.STABLE_FIRST,
}


def _merge_value(strategy: MergeStrategy, key: str, values: list[Any]) -> Any:
    if not values:
        return None
    if strategy == MergeStrategy.REPLACE:
        return values[-1]
    if strategy == MergeStrategy.STABLE_FIRST:
        return values[0]
    if strategy == MergeStrategy.STABLE_LAST:
        return values[-1]
    if strategy == MergeStrategy.FAIL_ON_CONFLICT:
        base = values[0]
        for v in values[1:]:
            if v != base:
                raise MergeConflictError(f"key {key!r}: {base!r} vs {v!r}")
        return base
    if strategy == MergeStrategy.APPEND:
        out: list[Any] = []
        for v in values:
            if isinstance(v, list):
                out.extend(v)
            else:
                out.append(v)
        return out
    if strategy == MergeStrategy.MAX:
        return max(values)
    if strategy == MergeStrategy.MIN:
        return min(values)
    if strategy == MergeStrategy.SET_UNION:
        acc: set[Any] = set()
        for v in values:
            if isinstance(v, (list, tuple, set)):
                acc.update(v)
            else:
                acc.add(v)
        return sorted(acc, key=lambda x: str(x))
    raise ValueError(f"unknown strategy {strategy}")


def merge_typed_state_diffs(
    items: list[tuple[str, StateDiff]],
    *,
    policies: dict[str, MergeStrategy] | None = None,
    policy_registry: dict[str, MergeStrategy] | None = None,
) -> StateDiff:
    """
    Merge branch diffs in deterministic ``node_id`` order using explicit strategies.
    Namespaces keys as ``dist_<node_id>_added_<k>`` / ``dist_<node_id>_updated_<k>`` for parity
    with :func:`distributed.merge.merge_state_diffs_deterministic`, then folds inner
    payloads when keys match registry strategies (same logical key aggregated across branches).
    """

    pol = dict(DEFAULT_MERGE_POLICIES)
    if policies:
        pol.update(policies)
    if policy_registry:
        pol.update(policy_registry)

    sorted_items = sorted(items, key=lambda x: x[0])
    added: dict[str, Any] = {}
    updated: dict[str, Any] = {}
    removed_set: set[str] = set()

    for node_id, sd in sorted_items:
        prefix = f"dist_{node_id}"
        for k in sorted(sd.added.keys(), key=str):
            added[f"{prefix}_added_{k}"] = sd.added[k]
        for k in sorted(sd.updated.keys(), key=str):
            uk = f"{k}_{node_id}"
            updated[uk] = sd.updated[k]
        removed_set.update(sd.removed)

    # Deterministic fold of parallel_join-style dicts (optional second pass)
    join_values = [v for k, v in sorted(added.items()) if k.endswith("_added_parallel_join")]
    if len(join_values) >= 2:
        st = pol.get("parallel_join", MergeStrategy.STABLE_FIRST)
        try:
            merged_branches: dict[str, Any] = {}
            for obj in join_values:
                if isinstance(obj, dict):
                    for bk, bv in sorted(obj.items(), key=lambda x: str(x[0])):
                        if bk not in merged_branches:
                            merged_branches[bk] = []
                        merged_branches[bk].append(bv)
            folded: dict[str, Any] = {}
            for bk, vs in sorted(merged_branches.items(), key=lambda x: str(x[0])):
                folded[bk] = _merge_value(st, bk, vs)
            added["typed_merged_parallel_join"] = folded
        except MergeConflictError:
            raise

    return StateDiff(added=dict(sorted(added.items(), key=lambda x: str(x[0]))), updated=updated, removed=sorted(removed_set))
