from __future__ import annotations

import hashlib
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from ..effect_log import EffectEventType, append_effect_event
from ..effects import EffectDescriptor, EffectKind, classify_effect, deterministic_effect_id, effect_fingerprint
from ..policy import PolicyDecision, PolicyEngine


def _sha256_text(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def build_file_effect(
    *,
    task_id: str,
    kind: EffectKind,
    path: str,
    args: dict[str, Any],
    replay_mode: str,
    idempotency_key: str | None = None,
) -> EffectDescriptor:
    afp = effect_fingerprint(kind=kind, target=str(path), args=args)
    idem = str(idempotency_key or afp)
    eid = deterministic_effect_id(
        task_id=task_id,
        branch_id="",
        kind=kind,
        target=str(path),
        args_fingerprint=afp,
        idempotency_key=idem,
    )
    pol = classify_effect(kind=kind, replay_mode=str(replay_mode))  # type: ignore[arg-type]
    return EffectDescriptor(
        effect_id=eid,
        kind=kind,
        target=str(path),
        args_fingerprint=afp,
        idempotency_key=idem,
        replay_policy=pol,
        transaction_group=None,
        branch_id="",
        task_id=task_id,
    )


@dataclass
class FileOpResult:
    ok: bool
    effect_id: str
    path: str
    kind: str
    before_sha256: str
    after_sha256: str
    detail: str = ""


def read_file_via_effect(
    *,
    task_id: str,
    path: Path,
    settings: Any,
) -> tuple[str, FileOpResult]:
    txt = path.read_text(encoding="utf-8", errors="replace") if path.is_file() else ""
    eff_log = getattr(settings, "effect_log_path", None)
    effs = bool(getattr(settings, "effects_enable", False)) and bool(eff_log)
    args = {"op": "read", "sha256": _sha256_text(txt), "exists": bool(path.is_file())}
    eff = build_file_effect(task_id=task_id, kind=EffectKind.READ_EXTERNAL, path=str(path), args=args, replay_mode=str(getattr(settings, "effect_replay_mode", "record")))
    if effs:
        append_effect_event(Path(str(eff_log)), EffectEventType.effect_declared, {"effect_id": eff.effect_id, "kind": eff.kind.value, "target": eff.target, "args_fingerprint": eff.args_fingerprint}, fsync=False)
        append_effect_event(Path(str(eff_log)), EffectEventType.effect_succeeded, {"effect_id": eff.effect_id, "result": args}, fsync=False)
    return txt, FileOpResult(ok=True, effect_id=eff.effect_id, path=str(path), kind=eff.kind.value, before_sha256=args["sha256"], after_sha256=args["sha256"])


def write_file_via_effect(
    *,
    task_id: str,
    path: Path,
    before: str,
    after: str,
    settings: Any,
    apply: bool,
) -> FileOpResult:
    eff_log = getattr(settings, "effect_log_path", None)
    effs = bool(getattr(settings, "effects_enable", False)) and bool(eff_log)
    args = {"op": "write", "before_sha256": _sha256_text(before), "after_sha256": _sha256_text(after)}
    eff = build_file_effect(task_id=task_id, kind=EffectKind.WRITE_EXTERNAL, path=str(path), args=args, replay_mode=str(getattr(settings, "effect_replay_mode", "record")))

    # Policy enforcement (opt-in).
    if getattr(settings, "policy_enable", False):
        pol = PolicyEngine(settings)
        subj = {"task_id": task_id, "branch_id": "", "receiver": "product_cli", "runtime_mode": "task"}
        d, _cap, _meta = pol.evaluate_effect(eff, subject=subj)
        if d != PolicyDecision.ALLOW:
            return FileOpResult(
                ok=False,
                effect_id=eff.effect_id,
                path=str(path),
                kind=eff.kind.value,
                before_sha256=args["before_sha256"],
                after_sha256=args["after_sha256"],
                detail=f"policy_{d.value.lower()}",
            )

    if effs:
        append_effect_event(Path(str(eff_log)), EffectEventType.effect_declared, {"effect_id": eff.effect_id, "kind": eff.kind.value, "target": eff.target, "args_fingerprint": eff.args_fingerprint}, fsync=False)
        append_effect_event(Path(str(eff_log)), EffectEventType.effect_started, {"effect_id": eff.effect_id}, fsync=False)

    if apply:
        path.parent.mkdir(parents=True, exist_ok=True)
        path.write_text(after, encoding="utf-8")
        ok = True
    else:
        ok = True

    if effs:
        append_effect_event(Path(str(eff_log)), EffectEventType.effect_succeeded, {"effect_id": eff.effect_id, "result": {"applied": bool(apply), **args}}, fsync=False)

    return FileOpResult(ok=ok, effect_id=eff.effect_id, path=str(path), kind=eff.kind.value, before_sha256=args["before_sha256"], after_sha256=args["after_sha256"], detail="applied" if apply else "dry_run")

