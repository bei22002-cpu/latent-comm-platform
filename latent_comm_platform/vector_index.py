# Copyright (c) 2026 John Beimfohr. All rights reserved.
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Literal

import numpy as np

from .embed import l2_normalize

VectorBackend = Literal["none", "faiss", "hnswlib"]


@dataclass
class VectorIndex:
    """
    Optional high-performance ANN layer. SQLite remains source-of-truth.
    Vectors must be L2-normalized for cosine-style retrieval with inner product.
    """

    dim: int
    backend: VectorBackend = "none"
    _faiss_index: Any = field(default=None, repr=False)
    _hnsw: Any = field(default=None, repr=False)
    _id_map: list[int] = field(default_factory=list)  # position -> memory_items.id
    _rev: dict[int, int] = field(default_factory=dict)  # memory id -> position

    def __post_init__(self) -> None:
        if self.backend == "faiss":
            try:
                import faiss  # type: ignore[import-not-found]

                self._faiss_index = faiss.IndexFlatIP(self.dim)
            except Exception:
                self.backend = "none"
                self._faiss_index = None
        elif self.backend == "hnswlib":
            try:
                import hnswlib  # type: ignore[import-not-found]

                idx = hnswlib.Index(space="cosine", dim=self.dim)
                idx.init_index(max_elements=200_000, ef_construction=200, M=16)
                idx.set_ef(50)
                self._hnsw = idx
            except Exception:
                self.backend = "none"
                self._hnsw = None

    def clear(self) -> None:
        self._id_map.clear()
        self._rev.clear()
        if self.backend == "faiss" and self._faiss_index is not None:
            import faiss  # type: ignore[import-not-found]

            self._faiss_index = faiss.IndexFlatIP(self.dim)
        elif self.backend == "hnswlib" and self._hnsw is not None:
            import hnswlib  # type: ignore[import-not-found]

            idx = hnswlib.Index(space="cosine", dim=self.dim)
            idx.init_index(max_elements=200_000, ef_construction=200, M=16)
            idx.set_ef(50)
            self._hnsw = idx

    def upsert(self, memory_row_id: int, vec: np.ndarray) -> None:
        if self.backend == "none":
            return
        v = l2_normalize(vec.astype(np.float32)).reshape(1, -1)
        if self.backend == "faiss" and self._faiss_index is not None:
            pos = self._rev.get(memory_row_id)
            if pos is not None:
                # flat index: no update; rebuild from DB is the safe path for production
                return
            self._faiss_index.add(v)
            self._id_map.append(memory_row_id)
            self._rev[memory_row_id] = len(self._id_map) - 1
        elif self.backend == "hnswlib" and self._hnsw is not None:
            if memory_row_id in self._rev:
                return
            new_id = len(self._id_map)
            self._hnsw.add_items(v, np.asarray([new_id], dtype=np.int64))
            self._id_map.append(memory_row_id)
            self._rev[memory_row_id] = new_id

    def search(self, query: np.ndarray, top_k: int) -> list[tuple[int, float]]:
        if self.backend == "none":
            return []
        q = l2_normalize(query.astype(np.float32)).reshape(1, -1)
        if self.backend == "faiss" and self._faiss_index is not None:
            if self._faiss_index.ntotal == 0:
                return []
            sims, idxs = self._faiss_index.search(q, min(top_k, self._faiss_index.ntotal))
            out: list[tuple[int, float]] = []
            for j, sim in zip(idxs[0], sims[0]):
                if j < 0 or j >= len(self._id_map):
                    continue
                out.append((self._id_map[int(j)], float(sim)))
            return out
        if self.backend == "hnswlib" and self._hnsw is not None:
            if len(self._id_map) == 0:
                return []
            labels, distances = self._hnsw.knn_query(q, k=min(top_k, len(self._id_map)))
            out = []
            for lab, dist in zip(labels[0], distances[0]):
                if int(lab) < 0 or int(lab) >= len(self._id_map):
                    continue
                # cosine space: distance is 1 - cos for hnswlib 'cosine' in some versions; use cosine_sim
                mid = self._id_map[int(lab)]
                out.append((mid, 1.0 - float(dist)))
            return out
        return []

    async def rebuild_from_db(self, fetch_all_embeddings: Any) -> None:
        """
        fetch_all_embeddings: async () -> list[tuple[int, np.ndarray]]  (row_id, vec)
        """
        self.clear()
        rows = await fetch_all_embeddings()
        for row_id, vec in rows:
            self.upsert(row_id, vec)
