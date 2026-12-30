# Copyright (c) 2026 John Beimfohr. All rights reserved.
from __future__ import annotations

import re
from typing import Iterable

from .protocol import CRPAtom, CRPOp, Intent


def _tokens(s: str) -> list[str]:
    return [t for t in re.split(r"\s+", s.lower().strip()) if t]


def _norm_entity_phrase(words: Iterable[str]) -> str:
    return "_".join(w for w in words if w)[:80].upper()


def infer_intent_from_text(text: str) -> Intent:
    t = text.lower()
    if any(x in t for x in ("why", "what is", "explain", "how does", "?")):
        return Intent.query
    if any(x in t for x in ("review", "critique", "check", "validate")):
        return Intent.critique
    if any(x in t for x in ("run", "execute", "deploy", "build", "create", "implement", "add")):
        return Intent.execute
    return Intent.plan


def compile_nl_to_crp(text: str) -> list[CRPAtom]:
    """
    Deterministic NL → CRP atoms (no LLM). Edge-only: used at human boundary.
    """
    intent = infer_intent_from_text(text)
    atoms: list[CRPAtom] = [
        CRPAtom(op=CRPOp.INTENT, args={"v": intent.value.upper()}),
    ]

    toks = _tokens(text)
    # crude action verbs
    action = "CREATE"
    if any(w in toks for w in ("fix", "repair", "debug")):
        action = "FIX"
    elif any(w in toks for w in ("delete", "remove")):
        action = "DELETE"
    elif any(w in toks for w in ("query", "lookup", "find")):
        action = "QUERY"

    # target heuristics
    target = "ARTIFACT"
    if "fastapi" in toks or "api" in toks:
        target = "FASTAPI_ENDPOINT"
    elif "sqlite" in toks or "database" in toks:
        target = "SQLITE_SCHEMA"
    elif "test" in toks:
        target = "TEST_SUITE"
    elif "docker" in toks:
        target = "CONTAINER_IMAGE"

    atoms.append(CRPAtom(op=CRPOp.ACTION, args={"v": action}))
    atoms.append(CRPAtom(op=CRPOp.TARGET, args={"v": target}))

    # entities: quoted strings
    for q in re.findall(r'"([^"]+)"', text):
        if q.strip():
            atoms.append(CRPAtom(op=CRPOp.ENTITY, args={"v": _norm_entity_phrase([q.strip().lower()])}))
    # numbers as constraints
    for num in re.findall(r"\b\d+\b", text):
        atoms.append(CRPAtom(op=CRPOp.CONSTRAINT, args={"kind": "NUM", "v": num}))

    return atoms


def explain_crp_minimal(atoms: list[CRPAtom]) -> str:
    """CRP → minimal human-readable line (for final output only)."""
    parts: list[str] = []
    for a in atoms:
        if a.op == CRPOp.INTENT:
            parts.append(f"intent={a.args.get('v', '')}")
        elif a.op == CRPOp.ACTION:
            parts.append(f"action={a.args.get('v', '')}")
        elif a.op == CRPOp.TARGET:
            parts.append(f"target={a.args.get('v', '')}")
        elif a.op == CRPOp.ENTITY:
            parts.append(f"entity={a.args.get('v', '')}")
        elif a.op == CRPOp.CONSTRAINT:
            parts.append(f"constraint({a.args.get('kind', '')})={a.args.get('v', '')}")
        elif a.op == CRPOp.GOAL:
            parts.append("goal")
        elif a.op == CRPOp.STEP:
            parts.append(f"step:{a.args.get('id', '')}")
        else:
            parts.append(a.op.value.lower())
    return "; ".join(parts) if parts else "(empty)"
