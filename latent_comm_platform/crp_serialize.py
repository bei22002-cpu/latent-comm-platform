# Copyright (c) 2026 John Beimfohr. All rights reserved.
from __future__ import annotations

import json
import re
from typing import Any

from .protocol import CRPAtom, CRPPacket, Intent, StateDiff

_NON_FINITE = {"nan", "inf", "-inf"}


def normalize_json_value(v: Any) -> Any:
    """Deterministic JSON-like normalization for fingerprinting."""
    if v is None or isinstance(v, (bool, int)):
        return v
    if isinstance(v, float):
        if str(v).lower() in _NON_FINITE:
            return str(v)
        # canonical float string
        return float(f"{v:.12g}")
    if isinstance(v, str):
        return v
    if isinstance(v, dict):
        return {str(k): normalize_json_value(v[k]) for k in sorted(v.keys(), key=lambda x: str(x))}
    if isinstance(v, (list, tuple)):
        return [normalize_json_value(x) for x in v]
    return str(v)


def state_diff_stable_json(diff: StateDiff | None) -> str:
    if diff is None:
        return "null"
    d = normalize_json_value(diff.model_dump())
    return json.dumps(d, sort_keys=True, separators=(",", ":"), ensure_ascii=False)


def canonical_atoms_representation(atoms: list[CRPAtom]) -> str:
    """
    Order-independent: sort atoms by canonical tuple (op, args_json, w).
    """
    rep: list[tuple[str, str, str]] = []
    for a in atoms:
        args_norm = normalize_json_value(dict(a.args))
        args_json = json.dumps(args_norm, sort_keys=True, separators=(",", ":"), ensure_ascii=False)
        w = f"{float(a.w):.6f}"
        rep.append((a.op.value, args_json, w))
    rep.sort(key=lambda x: (x[0], x[1], x[2]))
    return json.dumps(rep, separators=(",", ":"), ensure_ascii=False)


def fingerprint_payload(
    *,
    version: str,
    atoms: list[CRPAtom],
    intent: Intent,
    task_id: str,
    state_diff: StateDiff | None,
) -> bytes:
    lines = [
        f"crp_fp_v2|v={version}",
        f"intent={intent.value}",
        f"task_id={task_id}",
        f"atoms={canonical_atoms_representation(atoms)}",
        f"diff={state_diff_stable_json(state_diff)}",
    ]
    return "\n".join(lines).encode("utf-8")
