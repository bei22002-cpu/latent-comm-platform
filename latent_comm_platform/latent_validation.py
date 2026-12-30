# Copyright (c) 2026 John Beimfohr. All rights reserved.
from __future__ import annotations

import re
from typing import Any

from .crp_isa import validate_packet_atoms
from .protocol import AgentMessage, CRPAtom, Intent


class LatentOnlyViolation(Exception):
    """Raised when a message violates latent-only constraints."""


_SENTENCE_RE = re.compile(r"[.!?]\s+[A-Z]|\.\s*$")
_MULTI_SENTENCE = re.compile(r"(?:[.!?]\s+){2,}")


def _looks_like_prose(s: str) -> bool:
    if len(s) < 40:
        return False
    words = s.split()
    if len(words) < 12:
        return False
    if _MULTI_SENTENCE.search(s) or _SENTENCE_RE.search(s):
        return True
    return False


def _scan_value(v: Any, *, path: str) -> None:
    if isinstance(v, str):
        if _looks_like_prose(v):
            raise LatentOnlyViolation(f"prose-like string at {path}: {v[:80]!r}...")
    elif isinstance(v, dict):
        for k in sorted(v.keys()):
            _scan_value(v[k], path=f"{path}.{k}")
    elif isinstance(v, (list, tuple)):
        for i, x in enumerate(v):
            _scan_value(x, path=f"{path}[{i}]")


def _scan_atoms(atoms: list[CRPAtom]) -> None:
    for i, a in enumerate(atoms):
        for k in sorted(a.args.keys()):
            _scan_value(a.args[k], path=f"crp.atoms[{i}].args.{k}")


def validate_strict_symbolic_message(msg: AgentMessage) -> None:
    """
    Schema-level symbolic constraints (enums / short tokens / phrase caps on GOAL.g).
    """

    if msg.crp:
        validate_strict_symbolic_atoms(msg.crp.atoms)


def validate_strict_symbolic_atoms(atoms: list[CRPAtom]) -> None:
    validate_packet_atoms(atoms, strict_symbolic_mode=True, normalize=True)


def validate_latent_only_message(msg: AgentMessage) -> None:
    """
    If violated, raises LatentOnlyViolation.
    Allows short symbolic strings; rejects likely full sentences / multi-sentence prose in text and CRP args.
    """
    if msg.text:
        t = msg.text.strip()
        if t:
            raise LatentOnlyViolation("message.text must be empty in latent-only mode")
    _scan_atoms(msg.crp.atoms if msg.crp else [])
