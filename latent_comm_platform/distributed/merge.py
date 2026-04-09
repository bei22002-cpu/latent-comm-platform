from __future__ import annotations

from typing import Any

from ..protocol import StateDiff


def merge_state_diffs_deterministic(
    items: list[tuple[str, StateDiff]],
    *,
    use_typed_merge: bool = False,
    merge_policies: dict[str, Any] | None = None,
) -> StateDiff:
    """
    Merge multiple branch StateDiffs in stable ``node_id`` order.
    Top-level ``added`` keys are namespaced as ``dist_<node_id>_<key>`` to avoid collisions.
    ``updated`` keys use ``<key>.<node_id>`` for leaf conflicts.
    ``removed`` sorted unique.
    """

    if use_typed_merge:
        from ..typed_merge import merge_typed_state_diffs

        policies = None
        if merge_policies is not None:
            policies = dict(merge_policies)
        return merge_typed_state_diffs(items, policies=policies)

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

    return StateDiff(added=added, updated=updated, removed=sorted(removed_set))


def result_identity_hash(
    *,
    work_unit_fingerprint: str,
    worker_id: str,
    bytecode_sha256: str,
    merge_order: list[str],
    outcome_status: str,
    state_diff_dump: dict[str, Any],
    schema_versions: dict[str, str] | None = None,
) -> str:
    """Deterministic replay id for a distributed step."""

    import hashlib
    import json

    blob = json.dumps(
        {
            "wu_fp": work_unit_fingerprint,
            "worker_id": worker_id,
            "bc": bytecode_sha256,
            "merge_order": merge_order,
            "status": outcome_status,
            "sd": state_diff_dump,
            "schema": schema_versions or {},
        },
        sort_keys=True,
        separators=(",", ":"),
    ).encode("utf-8")
    return hashlib.sha256(blob).hexdigest()
