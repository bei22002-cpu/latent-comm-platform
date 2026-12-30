# Copyright (c) 2026 John Beimfohr. All rights reserved.
from __future__ import annotations

from typing import Any

from .protocol import StateDiff


def merge_committed_branch(*, committed: tuple[str, StateDiff], discarded: list[tuple[str, StateDiff]]) -> StateDiff:
    """
    Deterministic commit semantics: only the committed branch diff is applied.
    Discarded diffs are ignored by construction (but may be logged/audited elsewhere).
    """

    _bid, diff = committed
    return diff


def discard_branch_state(*, branch_id: str, diff: StateDiff) -> dict[str, Any]:
    """Return a small deterministic audit payload (no state effect)."""

    return {"branch_id": str(branch_id), "discarded": True, "keys_added": sorted(list(diff.added.keys()))[:16]}

