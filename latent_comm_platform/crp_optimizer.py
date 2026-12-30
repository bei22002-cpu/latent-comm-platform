# Copyright (c) 2026 John Beimfohr. All rights reserved.
from __future__ import annotations

from typing import Callable

from .crp_serialize import canonical_atoms_representation
from .protocol import CRPAtom, CRPOp


def _atom_key(a: CRPAtom) -> str:
    return canonical_atoms_representation([a])


def pass_dead_elimination(atoms: list[CRPAtom]) -> list[CRPAtom]:
    """Remove STEP atoms shadowed when a later identical STEP exists (same id+do+obj)."""
    seen: set[tuple[str, str, str]] = set()
    out: list[CRPAtom] = []
    for a in reversed(atoms):
        if a.op == CRPOp.STEP:
            key = (str(a.args.get("id", "")), str(a.args.get("do", "")), str(a.args.get("obj", "")))
            if key in seen:
                continue
            seen.add(key)
        out.append(a)
    out.reverse()
    return out


def pass_dedupe(atoms: list[CRPAtom]) -> list[CRPAtom]:
    seen: set[str] = set()
    out: list[CRPAtom] = []
    for a in atoms:
        k = _atom_key(a)
        if k in seen:
            continue
        seen.add(k)
        out.append(a)
    return out


def pass_merge_adjacent_ok(atoms: list[CRPAtom]) -> list[CRPAtom]:
    """Merge consecutive OK with same q."""
    if len(atoms) < 2:
        return atoms
    out: list[CRPAtom] = [atoms[0]]
    for a in atoms[1:]:
        prev = out[-1]
        if (
            prev.op == CRPOp.OK
            and a.op == CRPOp.OK
            and prev.args.get("q") == a.args.get("q")
            and prev.args.keys() == a.args.keys()
        ):
            out[-1] = CRPAtom(op=CRPOp.OK, args=dict(prev.args), w=max(prev.w, a.w))
        else:
            out.append(a)
    return out


def pass_compress_weights(atoms: list[CRPAtom], *, max_w: float = 1.0) -> list[CRPAtom]:
    return [
        CRPAtom(op=a.op, args=dict(a.args), w=min(max_w, round(float(a.w), 4)))
        for a in atoms
    ]


def pass_reorder_executable_prefix(atoms: list[CRPAtom]) -> list[CRPAtom]:
    """
    Place INTENT, ACTION, TARGET, CONSTRAINT, ENTITY before STEP/TOOL for cheaper early dispatch.
    """
    hi: list[CRPAtom] = []
    mid: list[CRPAtom] = []
    lo: list[CRPAtom] = []
    hi_ops = {CRPOp.INTENT, CRPOp.ACTION, CRPOp.TARGET, CRPOp.CONSTRAINT, CRPOp.ENTITY, CRPOp.GOAL}
    for a in atoms:
        if a.op in hi_ops:
            hi.append(a)
        elif a.op in {CRPOp.STEP, CRPOp.SUBGOAL}:
            lo.append(a)
        else:
            mid.append(a)
    return hi + mid + lo


def optimize_crp_atoms(
    atoms: list[CRPAtom],
    passes: list[Callable[[list[CRPAtom]], list[CRPAtom]]] | None = None,
) -> tuple[list[CRPAtom], dict]:
    meta: dict = {"passes": []}
    if passes is None:
        passes = [
            pass_reorder_executable_prefix,
            pass_dead_elimination,
            pass_dedupe,
            pass_merge_adjacent_ok,
            pass_compress_weights,
        ]
    cur = list(atoms)
    for p in passes:
        before = len(cur)
        cur = p(cur)
        meta["passes"].append({"name": p.__name__, "before": before, "after": len(cur)})
    meta["final_atoms"] = len(cur)
    return cur, meta
