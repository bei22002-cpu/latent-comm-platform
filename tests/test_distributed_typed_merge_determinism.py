from __future__ import annotations

import json

from latent_comm_platform.distributed.merge import merge_state_diffs_deterministic
from latent_comm_platform.protocol import StateDiff


def test_typed_distributed_merge_identical_across_runs() -> None:
    items = [
        (
            "a",
            StateDiff(
                added={"parallel_join": {"u": 1}},
                updated={"score": 0.5},
                removed=["z"],
            ),
        ),
        (
            "b",
            StateDiff(
                added={"parallel_join": {"v": 2}},
                updated={"score": 0.75},
                removed=[],
            ),
        ),
    ]
    m1 = merge_state_diffs_deterministic(items, use_typed_merge=True)
    m2 = merge_state_diffs_deterministic(items, use_typed_merge=True)
    j1 = json.dumps(m1.model_dump(), sort_keys=True, separators=(",", ":"))
    j2 = json.dumps(m2.model_dump(), sort_keys=True, separators=(",", ":"))
    assert j1 == j2
    assert "typed_merged_parallel_join" in m1.added
