from __future__ import annotations

from dataclasses import dataclass
from typing import TYPE_CHECKING

import numpy as np

from ..embed import HashingEmbedder, l2_normalize
from ..embeddings.hash_provider import HashEmbeddingProvider, _atoms_to_symbolic_dict

if TYPE_CHECKING:
    from ..protocol import CRPAtom


@dataclass
class LlamaCppEmbeddingProvider:
    """
    Optional GGUF embedding via llama-cpp-python (embedding mode).
    Falls back to hashing if the model fails to load or embed.
    """

    gguf_path: str
    n_ctx: int = 512
    n_threads: int = 4
    fallback_dim: int = 128

    def __post_init__(self) -> None:
        self._llama = None
        self._fallback_hash = HashingEmbedder(dim=self.fallback_dim)
        self._fallback = HashEmbeddingProvider(self._fallback_hash)
        try:
            from llama_cpp import Llama  # type: ignore[import-not-found]

            self._llama = Llama(
                model_path=self.gguf_path,
                embedding=True,
                logits_all=False,
                verbose=False,
                n_ctx=self.n_ctx,
                n_threads=self.n_threads,
            )
        except Exception:
            self._llama = None

    def _embed_llama(self, text: str) -> np.ndarray:
        assert self._llama is not None
        if hasattr(self._llama, "create_embedding"):
            out = self._llama.create_embedding(text)
            vec = np.asarray(out["data"][0]["embedding"], dtype=np.float32)
            return l2_normalize(vec)
        if hasattr(self._llama, "embed"):
            vec = np.asarray(self._llama.embed(text), dtype=np.float32)
            return l2_normalize(vec)
        raise RuntimeError("llama-cpp-python without embedding support")

    @property
    def dim(self) -> int:
        if self._llama is None:
            return self._fallback.dim
        try:
            v = self._embed_llama("x")
            return int(v.shape[0])
        except Exception:
            return self._fallback.dim

    def encode(self, text: str) -> np.ndarray:
        if self._llama is None:
            return self._fallback.encode(text)
        try:
            return self._embed_llama(text[: self.n_ctx * 4])
        except Exception:
            return self._fallback.encode(text)

    def encode_structured(self, atoms: list[CRPAtom]) -> np.ndarray:
        if self._llama is None:
            return self._fallback.encode_structured(atoms)
        # Latent-first: embed a minimal deterministic string from atoms, not NL prose.
        parts: list[str] = []
        for a in atoms:
            parts.append(f"{a.op.value}:{','.join(sorted(map(str, a.args.keys())))}")
        blob = "|".join(parts)[: self.n_ctx * 4]
        try:
            return self._embed_llama(blob)
        except Exception:
            sym = _atoms_to_symbolic_dict(atoms)
            return self._fallback_hash.embed_symbolic(sym)

    def encode_symbolic_dict(self, payload: dict) -> np.ndarray:
        if self._llama is None:
            return self._fallback.encode_symbolic_dict(payload)
        # Stable key-ordered string; not natural-language prose.
        keys = sorted(payload.keys())
        blob = "|".join(f"{k}={type(payload[k]).__name__}" for k in keys)[: self.n_ctx * 4]
        try:
            return self._embed_llama(blob)
        except Exception:
            return self._fallback_hash.embed_symbolic(payload)
