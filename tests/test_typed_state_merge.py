from __future__ import annotations

import pytest

from latent_comm_platform.protocol import StateDiff
from latent_comm_platform.state_schema import normalize_state_diff, validate_state_diff
from latent_comm_platform.typed_merge import (
    MergeConflictError,
    MergeStrategy,
    merge_typed_state_diffs,
)


def test_merge_deterministic_order() -> None:
    a = StateDiff(added={"parallel_join": {"x": 1}}, updated={}, removed=[])
    b = StateDiff(added={"parallel_join": {"y": 2}}, updated={}, removed=[])
    m = merge_typed_state_diffs([("b", b), ("a", a)])
    keys = sorted(m.added.keys())
    assert keys == sorted(keys)
    assert m.added["dist_a_added_parallel_join"] == {"x": 1}
    assert m.added["dist_b_added_parallel_join"] == {"y": 2}


def test_fail_on_conflict_policy() -> None:
    pol = {"parallel_join": MergeStrategy.FAIL_ON_CONFLICT}
    a = StateDiff(added={"parallel_join": {"k": 1}}, updated={}, removed=[])
    b = StateDiff(added={"parallel_join": {"k": 2}}, updated={}, removed=[])
    with pytest.raises(MergeConflictError):
        merge_typed_state_diffs([("a", a), ("b", b)], policies=pol)


def test_normalize_state_diff_strip_unknown() -> None:
    sd = StateDiff(added={"goal_fp": "x", "parallel_join": {"a": 1}}, updated={}, removed=[])
    n = normalize_state_diff(sd, strip_unknown=True)
    assert "goal_fp" not in n.added
    assert "parallel_join" in n.added


def test_validate_state_diff_allows_unknown_when_configured() -> None:
    sd = StateDiff(added={"custom_key": 1}, updated={}, removed=[])
    validate_state_diff(sd, allow_unknown=True, strict_fragments=False)
