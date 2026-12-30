# Copyright (c) 2026 John Beimfohr. All rights reserved.
from __future__ import annotations

import hashlib
from dataclasses import dataclass

from .crp import CRPCodec
from .crp_serialize import canonical_atoms_representation
from .protocol import CRPAtom, CRPPacket, CRPOp


def importance_score(atom: CRPAtom) -> float:
    """Higher = more important when pruning."""
    base = float(atom.w)
    op = atom.op
    # Prefer intent/target/action and failures over filler
    prio = {
        CRPOp.INTENT: 1.0,
        CRPOp.TARGET: 0.95,
        CRPOp.ACTION: 0.95,
        CRPOp.GOAL: 0.9,
        CRPOp.FAIL: 0.9,
        CRPOp.OK: 0.75,
        CRPOp.STEP: 0.65,
        CRPOp.TOOL: 0.7,
        CRPOp.RUN: 0.7,
        CRPOp.CONSTRAINT: 0.55,
        CRPOp.ENTITY: 0.5,
    }.get(op, 0.45)
    arg_bonus = min(0.2, 0.02 * len(atom.args))
    return base * prio + arg_bonus


@dataclass(frozen=True)
class CRPBudget:
    max_atoms: int
    max_bytes: int
    codec: CRPCodec = CRPCodec()

    def packet_bytes(self, pkt: CRPPacket) -> int:
        return len(self.codec.dumps(pkt))

    def enforce(self, pkt: CRPPacket) -> tuple[CRPPacket, dict]:
        """
        Enforce atom count and compressed byte budget.
        Drops lowest-importance atoms; if still too large, summarize into META atoms.
        """
        meta: dict = {}
        atoms = list(pkt.atoms)
        atoms.sort(key=importance_score, reverse=True)

        def trim_to_max_count(a: list[CRPAtom]) -> list[CRPAtom]:
            if len(a) <= self.max_atoms:
                return a
            meta["dropped_atoms"] = len(a) - self.max_atoms
            return a[: self.max_atoms]

        def compress_if_needed(a: list[CRPAtom]) -> list[CRPAtom]:
            trial = CRPPacket(version=pkt.version, atoms=a)
            b = self.packet_bytes(trial)
            if b <= self.max_bytes:
                return a
            # Second pass: keep top-K by importance within max_atoms already applied
            low = importance_score(a[-1]) if a else 0.0
            a2 = [x for x in a if importance_score(x) >= low + 1e-6 or x.op in {CRPOp.INTENT, CRPOp.FAIL}]
            a2 = trim_to_max_count(a2)
            trial2 = CRPPacket(version=pkt.version, atoms=a2)
            if self.packet_bytes(trial2) <= self.max_bytes:
                meta["note"] = "pruned_for_bytes"
                return a2
            # Summarize: deterministic digest of pre-prune atom multiset
            h = hashlib.sha256(canonical_atoms_representation(atoms).encode("utf-8")).hexdigest()[:16]
            summary = CRPAtom(
                op=CRPOp.STEP,
                args={"meta": "SUMMARY", "h": h, "n": len(atoms)},
                w=1.0,
            )
            keep_ops = {CRPOp.INTENT, CRPOp.TARGET, CRPOp.ACTION, CRPOp.FAIL}
            kept = [x for x in a2 if x.op in keep_ops][: max(0, self.max_atoms - 1)]
            kept.append(summary)
            meta["summarized"] = True
            return trim_to_max_count(kept)

        atoms = trim_to_max_count(atoms)
        atoms = compress_if_needed(atoms)
        out = CRPPacket(version=pkt.version, atoms=atoms)
        meta["final_atoms"] = len(out.atoms)
        meta["final_bytes"] = self.packet_bytes(out)
        return out, meta
