# Copyright (c) 2026 John Beimfohr. All rights reserved.
from __future__ import annotations

import hashlib
import math
from dataclasses import dataclass
from typing import Iterable

import numpy as np


def _stable_hash_bytes(s: str) -> bytes:
    return hashlib.blake2b(s.encode("utf-8"), digest_size=32).digest()


@dataclass(frozen=True)
class HashingEmbedder:
    """
    CPU-cheap, local, deterministic embedding.

    This is not SOTA semantic embedding, but it enables:
    - latent/structured message flow without external tokens
    - approximate semantic retrieval via consistent hashing

    You can swap this out for a local embedding model later.
    """

    dim: int = 128

    def embed_tokens(self, tokens: Iterable[str]) -> np.ndarray:
        v = np.zeros(self.dim, dtype=np.float32)
        for t in tokens:
            h = _stable_hash_bytes(t)
            # Use 16-bit chunks as indices and signs
            for i in range(0, 32, 2):
                u16 = (h[i] << 8) | h[i + 1]
                idx = u16 % self.dim
                sign = 1.0 if (u16 & 1) == 0 else -1.0
                v[idx] += sign
        return l2_normalize(v)

    def embed_text(self, text: str) -> np.ndarray:
        # Keep tokenization minimal and deterministic.
        toks = [t for t in text.lower().replace("\n", " ").split(" ") if t]
        return self.embed_tokens(toks)

    def embed_symbolic(self, symbols: dict) -> np.ndarray:
        # Flatten keys + scalar-ish values only to avoid blowing up.
        toks: list[str] = []
        for k in sorted(symbols.keys()):
            toks.append(f"k:{k}")
            v = symbols[k]
            if isinstance(v, (str, int, float, bool)):
                toks.append(f"v:{v}")
            elif isinstance(v, (list, tuple)) and len(v) <= 8:
                toks.extend([f"v:{x}" for x in v])
            else:
                toks.append("v:<complex>")
        return self.embed_tokens(toks)


def l2_normalize(v: np.ndarray) -> np.ndarray:
    n = float(np.linalg.norm(v))
    if n == 0.0:
        return v
    return v / n


def cosine_sim(a: np.ndarray, b: np.ndarray) -> float:
    # Assumes normalized; safe anyway.
    denom = float(np.linalg.norm(a) * np.linalg.norm(b))
    if denom == 0.0:
        return 0.0
    return float(np.dot(a, b) / denom)


def quantize_f16(v: np.ndarray) -> bytes:
    """
    Lossy compression for storage/transmission.
    """

    return np.asarray(v, dtype=np.float16).tobytes()


def dequantize_f16(b: bytes) -> np.ndarray:
    return np.frombuffer(b, dtype=np.float16).astype(np.float32)


def pack_unit_interval(x: float) -> int:
    # 0..1 -> 0..65535
    x = max(0.0, min(1.0, float(x)))
    return int(round(x * 65535.0))


def unpack_unit_interval(u16: int) -> float:
    return float(max(0, min(65535, int(u16)))) / 65535.0


def cheap_entropy_score(v: np.ndarray) -> float:
    """
    Rough score to decide pruning preference (higher => keep).
    """

    x = np.abs(v.astype(np.float32))
    s = float(np.sum(x))
    if s == 0.0:
        return 0.0
    p = x / s
    ent = -float(np.sum(p * np.log(p + 1e-9)))
    # Normalize by log(dim) into [0,1]
    return max(0.0, min(1.0, ent / math.log(len(v) + 1e-9)))

