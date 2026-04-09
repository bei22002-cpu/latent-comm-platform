from __future__ import annotations

from typing import Literal

from ..config import Settings
from ..embed import HashingEmbedder
from .base import EmbeddingProvider
from .gguf_provider import LlamaCppEmbeddingProvider
from .hash_provider import HashEmbeddingProvider
from .transformer_provider import SentenceTransformerProvider

EmbeddingBackend = Literal["hash", "gguf", "transformer"]


def build_embedding_provider(settings: Settings) -> EmbeddingProvider:
    raw = str(getattr(settings, "embedding_backend", "hash"))
    backend: EmbeddingBackend = raw if raw in {"hash", "gguf", "transformer"} else "hash"  # type: ignore[assignment]
    if backend == "gguf":
        path = settings.embedding_gguf_path or settings.llama_gguf_path or ""
        if path:
            return LlamaCppEmbeddingProvider(
                gguf_path=path,
                n_ctx=settings.llama_n_ctx,
                n_threads=settings.llama_n_threads,
                fallback_dim=settings.embedding_dim,
            )
        # Missing path → hash
        return HashEmbeddingProvider(HashingEmbedder(dim=settings.embedding_dim))
    if backend == "transformer":
        return SentenceTransformerProvider(
            model_name=settings.sentence_transformer_model,
            fallback_dim=settings.embedding_dim,
        )
    return HashEmbeddingProvider(HashingEmbedder(dim=settings.embedding_dim))
