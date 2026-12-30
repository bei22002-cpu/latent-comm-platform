# Copyright (c) 2026 John Beimfohr. All rights reserved.
from __future__ import annotations

import asyncio

from .compress import Compressor
from .config import get_settings
from .crp_learning import CRPLearningStore
from .embeddings.factory import build_embedding_provider
from .memory import MemoryStore
from .vector_index import VectorIndex


async def _main() -> None:
    s = get_settings()
    embedder = build_embedding_provider(s)
    vi = VectorIndex(dim=embedder.dim, backend=s.vector_index_backend) if s.vector_index_backend != "none" else None
    store = MemoryStore(db_path=s.db_path, embedder=embedder, compressor=Compressor(), vector_index=vi)
    await store.init()
    learn = CRPLearningStore(db_path=s.db_path, embedder=embedder)
    await learn.init()
    print(f"Initialized DB at {s.db_path} (embedding_backend={s.embedding_backend})")


def main() -> None:
    asyncio.run(_main())


if __name__ == "__main__":
    main()
