# Copyright (c) 2026 John Beimfohr. All rights reserved.
from __future__ import annotations

import json
import zlib
from dataclasses import dataclass
from typing import Any

from .protocol import CRPAtom, CRPPacket, CRPOp


@dataclass(frozen=True)
class CRPCodec:
    """
    CRP serialization aims to be:
    - small
    - deterministic
    - robust to schema evolution
    """

    compress_level: int = 6

    def to_compact_dict(self, pkt: CRPPacket) -> dict[str, Any]:
        atoms = []
        for a in pkt.atoms:
            atoms.append(
                {
                    "o": a.op.value,
                    "a": a.args,
                    "w": round(float(a.w), 4),
                }
            )
        return {"v": pkt.version, "atoms": atoms}

    def from_compact_dict(self, d: dict[str, Any]) -> CRPPacket:
        atoms_in = d.get("atoms", [])
        atoms: list[CRPAtom] = []
        for x in atoms_in:
            atoms.append(
                CRPAtom(
                    op=CRPOp(x["o"]),
                    args=dict(x.get("a", {})),
                    w=float(x.get("w", 1.0)),
                )
            )
        return CRPPacket(version=d.get("v", "crp-0.1"), atoms=atoms)

    def dumps(self, pkt: CRPPacket) -> bytes:
        data = json.dumps(self.to_compact_dict(pkt), separators=(",", ":"), ensure_ascii=False).encode("utf-8")
        return zlib.compress(data, level=self.compress_level)

    def loads(self, b: bytes) -> CRPPacket:
        raw = zlib.decompress(b)
        d = json.loads(raw.decode("utf-8"))
        return self.from_compact_dict(d)

