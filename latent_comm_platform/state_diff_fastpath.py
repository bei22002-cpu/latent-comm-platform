# Copyright (c) 2026 John Beimfohr. All rights reserved.
from __future__ import annotations

from typing import Any

from .protocol import StateDiff


def build_execution_fragment(*, node_id: str, status: str, marker: str) -> dict[str, Any]:
    return {"branch": str(node_id), "status": str(status), "marker": str(marker)}


def diff_add_error(*, marker: str, node_id: str, err: str, detail: str) -> StateDiff:
    # Deterministic minimal structure matching legacy failure payloads.
    return StateDiff(
        added={str(marker): {str(node_id): {"error": str(err), "detail": str(detail)}}},
        updated={},
        removed=[],
    )


def diff_add_kv(*, key: str, value: Any) -> StateDiff:
    return StateDiff(added={str(key): value}, updated={}, removed=[])

