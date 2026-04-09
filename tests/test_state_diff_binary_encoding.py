from __future__ import annotations

import json

from latent_comm_platform.distributed.state_diff_binary import decode_state_diff_binary, encode_state_diff_binary
from latent_comm_platform.protocol import StateDiff


def test_state_diff_binary_roundtrip_and_smaller_than_json_for_typical_diff() -> None:
    # For tiny diffs JSON can be smaller; use a more realistic diff size where
    # typed encoding amortizes overhead.
    added = {f"k{i}": {"x": i, "y": True, "s": "sym"} for i in range(60)}
    updated = {f"u{i}": [i, i + 1, i + 2] for i in range(40)}
    removed = [f"r{i}" for i in range(40)]
    diff = StateDiff(added=added, updated=updated, removed=removed)
    b = encode_state_diff_binary(diff)
    out = decode_state_diff_binary(b)
    assert out.model_dump() == diff.model_dump()

    legacy = json.dumps(diff.model_dump(), sort_keys=True, separators=(",", ":")).encode("utf-8")
    assert len(b) < len(legacy)

