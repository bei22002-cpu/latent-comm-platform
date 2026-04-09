from __future__ import annotations

from typing import TYPE_CHECKING, Any, Protocol, runtime_checkable

import numpy as np

if TYPE_CHECKING:
    from ..protocol import CRPAtom


@runtime_checkable
class EmbeddingProvider(Protocol):
    """Pluggable local embedder: text and structured CRP."""

    @property
    def dim(self) -> int: ...

    def encode(self, text: str) -> np.ndarray: ...

    def encode_structured(self, atoms: list["CRPAtom"]) -> np.ndarray: ...

    def encode_symbolic_dict(self, payload: dict[str, Any]) -> np.ndarray: ...
