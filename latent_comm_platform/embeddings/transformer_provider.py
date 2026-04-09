from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from ..embed import HashingEmbedder, l2_normalize
from ..embeddings.hash_provider import HashEmbeddingProvider, _atoms_to_symbolic_dict

if TYPE_CHECKING:
    from ..protocol import CRPAtom


@dataclass
class SentenceTransformerProvider:
    """
    Optional sentence-transformers backend (future/local semantic embedding).
    Install: pip install sentence-transformers
    """

    model_name: str
    fallback_dim: int = 384

    def __post_init__(self) -> None:
        self._model = None
        self._fallback_hash = HashingEmbedder(dim=self.fallback_dim)
        self._fallback = HashEmbeddingProvider(self._fallback_hash)
        try:
            from sentence_transformers import SentenceTransformer  # type: ignore[import-not-found]

            self._model = SentenceTransformer(self.model_name)
        except Exception:
            self._model = None

    @property
    def dim(self) -> int:
        if self._model is None:
            return self._fallback.dim
        try:
            return int(self._model.get_sentence_embedding_dimension())
        except Exception:
            return self._fallback.dim

    def encode(self, text: str) -> np.ndarray:
        if self._model is None:
            return self._fallback.encode(text)
        try:
            vec = self._model.encode(text, normalize_embeddings=True)
            return np.asarray(vec, dtype=np.float32).reshape(-1)
        except Exception:
            return self._fallback.encode(text)

    def encode_structured(self, atoms: list[CRPAtom]) -> np.ndarray:
        if self._model is None:
            return self._fallback.encode_structured(atoms)
        blob = " ".join(f"{a.op.value}({','.join(sorted(a.args.keys()))})" for a in atoms)
        try:
            vec = self._model.encode(blob, normalize_embeddings=True)
            return np.asarray(vec, dtype=np.float32).reshape(-1)
        except Exception:
            return self._fallback.encode_structured(atoms)

    def encode_symbolic_dict(self, payload: dict) -> np.ndarray:
        if self._model is None:
            return self._fallback.encode_symbolic_dict(payload)
        blob = "|".join(f"{k}:{type(payload[k]).__name__}" for k in sorted(payload.keys()))
        try:
            vec = self._model.encode(blob, normalize_embeddings=True)
            return np.asarray(vec, dtype=np.float32).reshape(-1)
        except Exception:
            return self._fallback.encode_symbolic_dict(payload)
