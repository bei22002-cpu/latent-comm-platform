from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from ..embed import HashingEmbedder, l2_normalize

if TYPE_CHECKING:
    from ..protocol import CRPAtom


def _atoms_to_symbolic_dict(atoms: list[CRPAtom]) -> dict:
    d: dict = {"atoms": []}
    for a in atoms:
        d["atoms"].append({"op": a.op.value, "args_keys": sorted(a.args.keys()), "w": round(float(a.w), 4)})
    return d


@dataclass
class HashEmbeddingProvider:
    """CPU-safe deterministic hash embedding (fallback)."""

    inner: HashingEmbedder

    @property
    def dim(self) -> int:
        return self.inner.dim

    def encode(self, text: str) -> np.ndarray:
        return self.inner.embed_text(text)

    def encode_structured(self, atoms: list[CRPAtom]) -> np.ndarray:
        return self.inner.embed_symbolic(_atoms_to_symbolic_dict(atoms))

    def encode_symbolic_dict(self, payload: dict) -> np.ndarray:
        return self.inner.embed_symbolic(payload)
