# Copyright (c) 2026 John Beimfohr. All rights reserved.
from __future__ import annotations

from typing import Any

from .protocol import StateDiff


def apply_state_diff(state: dict[str, Any], diff: StateDiff | None) -> None:
    """Mutate ``state`` in place using structured diff fields."""
    if diff is None:
        return
    for k in diff.removed:
        state.pop(k, None)
    state.update(diff.added)
    for key, val in diff.updated.items():
        if key in state and isinstance(state[key], dict) and isinstance(val, dict):
            state[key].update(val)
        else:
            state[key] = val
