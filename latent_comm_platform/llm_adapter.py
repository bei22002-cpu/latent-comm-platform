# Copyright (c) 2026 John Beimfohr. All rights reserved.
from __future__ import annotations

from dataclasses import dataclass


@dataclass
class LlamaCppGenerator:
    """
    Optional local text generation via llama-cpp-python (GGUF, CPU, quantized).
    Use only for low-confidence escalation or human-facing expansion at the edge.
    """

    gguf_path: str
    n_ctx: int = 2048
    n_threads: int = 4
    verbose: bool = False

    def __post_init__(self) -> None:
        self._llama = None
        try:
            from llama_cpp import Llama  # type: ignore[import-not-found]

            self._llama = Llama(
                model_path=self.gguf_path,
                n_ctx=self.n_ctx,
                n_threads=self.n_threads,
                verbose=self.verbose,
            )
        except Exception:
            self._llama = None

    @property
    def available(self) -> bool:
        return self._llama is not None

    def generate(self, prompt: str, *, max_tokens: int = 256, temperature: float = 0.2) -> str:
        if self._llama is None:
            return ""
        out = self._llama(
            prompt[: self.n_ctx],
            max_tokens=max_tokens,
            temperature=temperature,
            top_p=0.9,
        )
        return str(out.get("choices", [{}])[0].get("text", "")).strip()
