# Copyright (c) 2026 John Beimfohr. All rights reserved.
from __future__ import annotations

import json
import re
from typing import Any

from .protocol import CRPAtom, CRPPacket, CRPOp


def crp_to_prompt(pkt: CRPPacket, *, max_atoms: int = 48) -> str:
    """
    Minimal CRP → instruction string for LLM translator (compact, not verbose NL).
    Output is a bracketed spec, not conversational prose.
    """
    lines: list[str] = ["CRP>translate_atoms"]
    for a in pkt.atoms[:max_atoms]:
        keys = ",".join(sorted(a.args.keys()))
        lines.append(f"[{a.op.value}|w={a.w:.4f}|k={keys}]")
    lines.append("OUT>lines like: OP|key=val|key=val (one atom per line)")
    return "\n".join(lines)


def normalize_llm_response_to_crp(
    raw: str,
    *,
    max_atoms: int = 32,
) -> tuple[CRPPacket | None, dict[str, Any]]:
    """
    Parse LLM output into CRP atoms. Rejects empty / invalid output.
    Accepts lines: OP|k=v|k=v  or JSON array of {op, args, w}
    """
    meta: dict[str, Any] = {"format": "lines"}
    raw = (raw or "").strip()
    if not raw:
        return None, {**meta, "error": "empty"}

    atoms: list[CRPAtom] = []

    # Try JSON array first
    if raw.startswith("["):
        try:
            data = json.loads(raw)
            if isinstance(data, list):
                for item in data[:max_atoms]:
                    if not isinstance(item, dict):
                        continue
                    op_s = str(item.get("op", "")).upper()
                    try:
                        op = CRPOp(op_s)
                    except ValueError:
                        continue
                    args = item.get("args") if isinstance(item.get("args"), dict) else {}
                    w = float(item.get("w", 1.0))
                    atoms.append(CRPAtom(op=op, args={str(k): args[k] for k in sorted(args.keys())}, w=w))
                if atoms:
                    return CRPPacket(atoms=atoms), {**meta, "format": "json"}
        except json.JSONDecodeError:
            pass

    for line in raw.splitlines():
        line = line.strip()
        if not line or line.startswith("#"):
            continue
        if "|" not in line:
            continue
        parts = [p.strip() for p in line.split("|")]
        op_raw = parts[0].upper()
        try:
            op = CRPOp(op_raw)
        except ValueError:
            continue
        args: dict[str, Any] = {}
        for p in parts[1:]:
            if "=" not in p:
                continue
            k, _, v = p.partition("=")
            k, v = k.strip(), v.strip()
            if k:
                args[k] = v
        atoms.append(CRPAtom(op=op, args=args, w=1.0))
        if len(atoms) >= max_atoms:
            break

    if not atoms:
        # Fallback: token-like line to CONSTRAINT atoms
        cleaned = re.sub(r"\s+", " ", raw)[:500]
        if cleaned:
            atoms = [CRPAtom(op=CRPOp.CONSTRAINT, args={"raw": cleaned[:200]}, w=0.5)]
            return CRPPacket(atoms=atoms), {**meta, "fallback": "constraint_blob"}

    return (CRPPacket(atoms=atoms), meta) if atoms else (None, {**meta, "error": "unparsed"})
