# Copyright (c) 2026 John Beimfohr. All rights reserved.
from __future__ import annotations

from typing import Any

from pydantic import BaseModel, ConfigDict, Field

from .protocol import StateDiff
from .schema_versions import STATE_SCHEMA_VERSION


class ExecutionState(BaseModel):
    """ExecutionAgent / VM-adjacent working fields."""

    model_config = ConfigDict(extra="allow")

    atoms_applied: list[dict[str, Any]] = Field(default_factory=list)
    handler_key: str | None = None
    vm: str | None = None


class PlanningState(BaseModel):
    model_config = ConfigDict(extra="allow")

    mode: str | None = None
    goal_fp: str | None = None
    dag_schedule: str | None = None
    crp_budget: dict[str, Any] = Field(default_factory=dict)


class CritiqueState(BaseModel):
    model_config = ConfigDict(extra="allow")

    ok: bool | None = None
    notes: str | None = Field(default=None, max_length=2048)


class ParallelJoinState(BaseModel):
    model_config = ConfigDict(extra="allow")

    branches: dict[str, Any] = Field(default_factory=dict)


class MemoryState(BaseModel):
    model_config = ConfigDict(extra="allow")

    need_llm: bool | None = None
    route_tier: str | None = None


class TypedStateMeta(BaseModel):
    model_config = ConfigDict(extra="forbid")

    schema_version: str = STATE_SCHEMA_VERSION
    strict: bool = False
    producer_node_id: str | None = None


FRAGMENT_SCHEMAS: dict[str, type[BaseModel]] = {
    "executor": ExecutionState,
    "planning": PlanningState,
    "critique": CritiqueState,
    "parallel_join": ParallelJoinState,
    "memory_route": MemoryState,
}


def validate_state_fragment(key: str, data: Any, *, strict: bool = True) -> dict[str, Any] | None:
    """
    Validate one top-level state key payload.
    Returns normalized dict or ``None`` if key has no schema (and not strict).
    """

    model = FRAGMENT_SCHEMAS.get(key)
    if model is None:
        if strict:
            raise ValueError(f"unknown state fragment key: {key!r}")
        return None
    if not isinstance(data, dict):
        if strict:
            raise TypeError(f"fragment {key!r} expects dict")
        return None
    return model.model_validate(data).model_dump()


def validate_state_diff(sd: StateDiff, *, allow_unknown: bool = True, strict_fragments: bool = False) -> None:
    """
    Optional schema pass on diff payloads.
    If ``allow_unknown`` and not ``strict_fragments``, skips unknown top-level keys.
    """

    for k in sd.added.keys():
        if k in FRAGMENT_SCHEMAS:
            validate_state_fragment(k, sd.added[k], strict=True)
        elif not allow_unknown:
            raise ValueError(f"unschemaed added key: {k!r}")
    for k in sd.updated.keys():
        if not allow_unknown and k not in FRAGMENT_SCHEMAS:
            raise ValueError(f"unschemaed updated key: {k!r}")


def normalize_state_diff(sd: StateDiff, *, strip_unknown: bool = False) -> StateDiff:
    """Return a copy with optional stripping of keys not in :data:`FRAGMENT_SCHEMAS`."""

    if not strip_unknown:
        return sd.model_copy(deep=True)
    added = {k: v for k, v in sd.added.items() if k in FRAGMENT_SCHEMAS}
    updated = {k: v for k, v in sd.updated.items() if k in FRAGMENT_SCHEMAS}
    return StateDiff(added=added, updated=updated, removed=list(sd.removed))
