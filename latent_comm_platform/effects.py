# Copyright (c) 2026 John Beimfohr. All rights reserved.
from __future__ import annotations

import hashlib
from dataclasses import dataclass
from enum import Enum
from typing import Any, Literal

from .crp_types import encode_typed_value_transport


class EffectKind(str, Enum):
    PURE = "PURE"
    READ_EXTERNAL = "READ_EXTERNAL"
    WRITE_EXTERNAL = "WRITE_EXTERNAL"
    NETWORK_CALL = "NETWORK_CALL"
    MODEL_CALL = "MODEL_CALL"
    TIME_READ = "TIME_READ"
    RANDOM_READ = "RANDOM_READ"
    STATEFUL_TOOL = "STATEFUL_TOOL"


class ReplayPolicy(str, Enum):
    RECORD_AND_REPLAY = "RECORD_AND_REPLAY"
    REEXECUTE_ALLOWED = "REEXECUTE_ALLOWED"
    FORBIDDEN_ON_REPLAY = "FORBIDDEN_ON_REPLAY"


EffectReplayMode = Literal["record", "replay", "strict"]


@dataclass(frozen=True)
class EffectDescriptor:
    effect_id: str
    kind: EffectKind
    target: str
    args_fingerprint: str
    idempotency_key: str
    replay_policy: ReplayPolicy
    transaction_group: str | None = None
    branch_id: str | None = None
    task_id: str | None = None

    def to_dict(self) -> dict[str, Any]:
        return {
            "effect_id": self.effect_id,
            "kind": self.kind.value,
            "target": self.target,
            "args_fingerprint": self.args_fingerprint,
            "idempotency_key": self.idempotency_key,
            "replay_policy": self.replay_policy.value,
            "transaction_group": self.transaction_group,
            "branch_id": self.branch_id,
            "task_id": self.task_id,
        }


def _sha256_hex(b: bytes) -> str:
    return hashlib.sha256(b).hexdigest()


def fingerprint_text(s: str) -> str:
    return _sha256_hex(str(s).encode("utf-8"))


def effect_fingerprint(*, kind: EffectKind, target: str, args: dict[str, Any]) -> str:
    """
    Deterministic effect identity for same semantic inputs.
    """

    payload = {"kind": kind.value, "target": str(target), "args": {k: args[k] for k in sorted(args.keys())}}
    blob = encode_typed_value_transport(payload)
    return hashlib.sha256(blob).hexdigest()


def deterministic_effect_id(
    *,
    task_id: str | None,
    branch_id: str | None,
    kind: EffectKind,
    target: str,
    args_fingerprint: str,
    idempotency_key: str,
) -> str:
    base = {
        "task_id": str(task_id or ""),
        "branch_id": str(branch_id or ""),
        "kind": kind.value,
        "target": str(target),
        "args_fingerprint": str(args_fingerprint),
        "idempotency_key": str(idempotency_key),
    }
    blob = encode_typed_value_transport(base)
    return hashlib.sha256(blob).hexdigest()


def classify_effect(*, kind: EffectKind, replay_mode: EffectReplayMode) -> ReplayPolicy:
    """
    Default classification rules. Callers may override per-handler.
    """

    if kind == EffectKind.PURE:
        return ReplayPolicy.REEXECUTE_ALLOWED
    if kind in {EffectKind.TIME_READ, EffectKind.RANDOM_READ}:
        return ReplayPolicy.RECORD_AND_REPLAY if replay_mode == "record" else ReplayPolicy.FORBIDDEN_ON_REPLAY
    if kind in {EffectKind.READ_EXTERNAL, EffectKind.NETWORK_CALL, EffectKind.MODEL_CALL}:
        return ReplayPolicy.RECORD_AND_REPLAY
    if kind in {EffectKind.WRITE_EXTERNAL, EffectKind.STATEFUL_TOOL}:
        return ReplayPolicy.RECORD_AND_REPLAY
    return ReplayPolicy.RECORD_AND_REPLAY


def build_model_call_effect(
    *,
    task_id: str | None,
    branch_id: str | None,
    model_provider: str,
    model_name: str,
    model_version: str | None,
    temperature: float,
    max_tokens: int,
    prompt_fingerprint: str,
    tool_context_fingerprint: str | None = None,
    structured_output_schema_fingerprint: str | None = None,
    idempotency_key: str | None = None,
    replay_mode: EffectReplayMode = "record",
) -> EffectDescriptor:
    """
    Formal MODEL_CALL effect descriptor. Response fingerprint is recorded later.
    Prompt/response raw text should not be logged by default (use fingerprints).
    """

    args = {
        "model_provider": str(model_provider),
        "model_name": str(model_name),
        "model_version": str(model_version or ""),
        "temperature": float(temperature),
        "max_tokens": int(max_tokens),
        "prompt_fingerprint": str(prompt_fingerprint),
        "tool_context_fingerprint": str(tool_context_fingerprint or ""),
        "structured_output_schema_fingerprint": str(structured_output_schema_fingerprint or ""),
    }
    afp = effect_fingerprint(kind=EffectKind.MODEL_CALL, target=f"{model_provider}:{model_name}", args=args)
    idem = str(idempotency_key or afp)
    eid = deterministic_effect_id(
        task_id=task_id,
        branch_id=branch_id,
        kind=EffectKind.MODEL_CALL,
        target=f"{model_provider}:{model_name}",
        args_fingerprint=afp,
        idempotency_key=idem,
    )
    pol = classify_effect(kind=EffectKind.MODEL_CALL, replay_mode=replay_mode)
    return EffectDescriptor(
        effect_id=eid,
        kind=EffectKind.MODEL_CALL,
        target=f"{model_provider}:{model_name}",
        args_fingerprint=afp,
        idempotency_key=idem,
        replay_policy=pol,
        transaction_group=None,
        branch_id=branch_id,
        task_id=task_id,
    )


def decide_model_call_replay_action(
    *,
    replay_mode: EffectReplayMode,
    has_recorded_output: bool,
    allow_reexecute: bool,
    require_recorded_on_replay: bool,
) -> Literal["use_recorded", "execute", "fail_missing_recorded"]:
    """
    Deterministic decision helper for model-call effects under replay.
    """
    rm = str(replay_mode)
    if has_recorded_output:
        return "use_recorded"
    if rm == "record":
        return "execute"
    if require_recorded_on_replay and not allow_reexecute:
        return "fail_missing_recorded"
    return "execute"

