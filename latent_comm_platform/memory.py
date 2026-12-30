# Copyright (c) 2026 John Beimfohr. All rights reserved.
from __future__ import annotations

import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import aiosqlite
import numpy as np

from .compress import Compressor
from .embed import cheap_entropy_score, cosine_sim, dequantize_f16, quantize_f16
from .embeddings.base import EmbeddingProvider
from .vector_index import VectorIndex

SCHEMA_SQL = """
PRAGMA journal_mode=WAL;
PRAGMA synchronous=NORMAL;

CREATE TABLE IF NOT EXISTS memory_items (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  created_at REAL NOT NULL,
  last_access_at REAL NOT NULL,
  task_id TEXT,
  agent_id TEXT,
  kind TEXT NOT NULL,

  -- compressed structured payload
  payload_z BLOB NOT NULL,

  -- vector for semantic retrieval (float16 bytes)
  emb_f16 BLOB NOT NULL,
  emb_dim INTEGER NOT NULL,

  -- scores for pruning/ranking
  importance REAL NOT NULL,
  entropy REAL NOT NULL,
  access_count INTEGER NOT NULL
);

CREATE INDEX IF NOT EXISTS idx_memory_kind ON memory_items(kind);
CREATE INDEX IF NOT EXISTS idx_memory_task ON memory_items(task_id);
CREATE INDEX IF NOT EXISTS idx_memory_agent ON memory_items(agent_id);
CREATE INDEX IF NOT EXISTS idx_memory_last_access ON memory_items(last_access_at);
"""


@dataclass
class MemoryItem:
    id: int
    created_at: float
    last_access_at: float
    task_id: str | None
    agent_id: str | None
    kind: str
    payload: dict[str, Any]
    embedding: np.ndarray
    importance: float
    entropy: float
    access_count: int


@dataclass
class MemoryStore:
    db_path: Path
    embedder: EmbeddingProvider
    compressor: Compressor
    vector_index: VectorIndex | None = None

    async def init(self) -> None:
        self.db_path.parent.mkdir(parents=True, exist_ok=True)
        async with aiosqlite.connect(self.db_path) as db:
            await db.executescript(SCHEMA_SQL)
            await db.commit()

    async def fetch_embeddings_for_reindex(self) -> list[tuple[int, np.ndarray]]:
        async with aiosqlite.connect(self.db_path) as db:
            cur = await db.execute("SELECT id, emb_f16 FROM memory_items")
            rows = await cur.fetchall()
        return [(int(r[0]), dequantize_f16(r[1])) for r in rows]

    async def put(
        self,
        *,
        kind: str,
        payload: dict[str, Any],
        task_id: str | None,
        agent_id: str | None,
        importance: float = 0.5,
        embedding: np.ndarray | None = None,
    ) -> int:
        now = time.time()
        emb = embedding if embedding is not None else self.embedder.encode_symbolic_dict(payload)
        emb = emb.astype(np.float32)
        ent = cheap_entropy_score(emb)
        emb_f16 = quantize_f16(emb)
        payload_z = self.compressor.dumps_json(payload)
        async with aiosqlite.connect(self.db_path) as db:
            cur = await db.execute(
                """
                INSERT INTO memory_items
                (created_at, last_access_at, task_id, agent_id, kind, payload_z, emb_f16, emb_dim, importance, entropy, access_count)
                VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?, 0)
                """,
                (now, now, task_id, agent_id, kind, payload_z, emb_f16, int(emb.shape[0]), float(importance), float(ent)),
            )
            await db.commit()
            row_id = int(cur.lastrowid)
        if self.vector_index is not None and self.vector_index.backend != "none":
            self.vector_index.upsert(row_id, emb)
        return row_id

    async def _rows_by_ids(
        self,
        ids: list[int],
        *,
        kind: str | None,
        task_id: str | None,
    ) -> list[tuple]:
        if not ids:
            return []
        placeholders = ",".join(["?"] * len(ids))
        where = [f"id IN ({placeholders})"]
        params: list[Any] = list(ids)
        if kind is not None:
            where.append("kind = ?")
            params.append(kind)
        if task_id is not None:
            where.append("task_id = ?")
            params.append(task_id)
        sql = f"""
            SELECT id, created_at, last_access_at, task_id, agent_id, kind, payload_z, emb_f16, emb_dim, importance, entropy, access_count
            FROM memory_items
            WHERE {" AND ".join(where)}
        """
        async with aiosqlite.connect(self.db_path) as db:
            cur = await db.execute(sql, tuple(params))
            return await cur.fetchall()

    async def get_by_id(self, item_id: int) -> MemoryItem | None:
        async with aiosqlite.connect(self.db_path) as db:
            cur = await db.execute(
                """
                SELECT id, created_at, last_access_at, task_id, agent_id, kind, payload_z, emb_f16, emb_dim, importance, entropy, access_count
                FROM memory_items WHERE id = ?
                """,
                (item_id,),
            )
            row = await cur.fetchone()
            if row is None:
                return None
            await db.execute(
                "UPDATE memory_items SET last_access_at = ?, access_count = access_count + 1 WHERE id = ?",
                (time.time(), item_id),
            )
            await db.commit()

        payload = self.compressor.loads_json(row[6])
        emb = dequantize_f16(row[7])
        return MemoryItem(
            id=int(row[0]),
            created_at=float(row[1]),
            last_access_at=float(row[2]),
            task_id=row[3],
            agent_id=row[4],
            kind=row[5],
            payload=payload,
            embedding=emb,
            importance=float(row[9]),
            entropy=float(row[10]),
            access_count=int(row[11]),
        )

    async def semantic_search(
        self,
        *,
        query_embedding: np.ndarray,
        top_k: int = 8,
        kind: str | None = None,
        task_id: str | None = None,
    ) -> list[MemoryItem]:
        q = query_embedding.astype(np.float32)
        rows: list[tuple] = []
        ann_order: dict[int, float] = {}

        if self.vector_index is not None and self.vector_index.backend != "none":
            ann = self.vector_index.search(q, max(top_k * 20, 50))
            if ann:
                for mid, sim in ann:
                    ann_order[int(mid)] = float(sim)
                ids = list(ann_order.keys())
                rows = await self._rows_by_ids(ids, kind=kind, task_id=task_id)

        if not rows:
            async with aiosqlite.connect(self.db_path) as db:
                where_clause: list[str] = []
                params: list[Any] = []
                if kind is not None:
                    where_clause.append("kind = ?")
                    params.append(kind)
                if task_id is not None:
                    where_clause.append("task_id = ?")
                    params.append(task_id)
                where_sql = ("WHERE " + " AND ".join(where_clause)) if where_clause else ""
                cur = await db.execute(
                    f"""
                    SELECT id, created_at, last_access_at, task_id, agent_id, kind, payload_z, emb_f16, emb_dim, importance, entropy, access_count
                    FROM memory_items
                    {where_sql}
                    ORDER BY last_access_at DESC
                    LIMIT 2000
                    """,
                    tuple(params),
                )
                rows = await cur.fetchall()

        scored: list[tuple[float, tuple]] = []
        for r in rows:
            emb = dequantize_f16(r[7])
            sim = cosine_sim(q, emb)
            boost = ann_order.get(int(r[0]), sim)
            score = max(sim, boost) * 0.75 + float(r[9]) * 0.2 + float(r[10]) * 0.05
            scored.append((score, r))
        scored.sort(key=lambda x: x[0], reverse=True)
        out: list[MemoryItem] = []
        for score, r in scored[:top_k]:
            payload = self.compressor.loads_json(r[6])
            emb = dequantize_f16(r[7])
            out.append(
                MemoryItem(
                    id=int(r[0]),
                    created_at=float(r[1]),
                    last_access_at=float(r[2]),
                    task_id=r[3],
                    agent_id=r[4],
                    kind=r[5],
                    payload=payload | {"_score": float(score)},
                    embedding=emb,
                    importance=float(r[9]),
                    entropy=float(r[10]),
                    access_count=int(r[11]),
                )
            )
        return out

    async def prune(self, *, max_items: int, target_items: int) -> dict[str, Any]:
        async with aiosqlite.connect(self.db_path) as db:
            cur = await db.execute("SELECT COUNT(*) FROM memory_items")
            row = await cur.fetchone()
            total = int(row[0]) if row else 0
            if total <= max_items:
                return {"total": total, "deleted": 0, "kept": total}

            cur2 = await db.execute(
                """
                SELECT id, created_at, last_access_at, importance, entropy, access_count
                FROM memory_items
                ORDER BY last_access_at DESC
                """,
            )
            rows = await cur2.fetchall()

            now = time.time()
            scored: list[tuple[float, int]] = []
            for r in rows:
                item_id = int(r[0])
                last_access = float(r[2])
                imp = float(r[3])
                ent = float(r[4])
                access = int(r[5])
                age_days = max(0.0, (now - last_access) / 86400.0)
                recency = 1.0 / (1.0 + age_days)
                freq = min(1.0, access / 20.0)
                keep_score = recency * 0.6 + imp * 0.25 + ent * 0.1 + freq * 0.05
                scored.append((keep_score, item_id))

            scored.sort(key=lambda x: x[0], reverse=True)
            keep_ids = set(item_id for _, item_id in scored[:target_items])
            delete_ids = [item_id for _, item_id in scored[target_items:]]

            if delete_ids:
                chunk = 500
                for i in range(0, len(delete_ids), chunk):
                    ids = delete_ids[i : i + chunk]
                    qmarks = ",".join(["?"] * len(ids))
                    await db.execute(f"DELETE FROM memory_items WHERE id IN ({qmarks})", tuple(ids))
                await db.commit()

            # Keep ANN layer consistent: rebuild from DB after bulk delete
            if self.vector_index is not None and self.vector_index.backend != "none" and delete_ids:
                await self.vector_index.rebuild_from_db(self.fetch_embeddings_for_reindex)

            return {"total": total, "deleted": len(delete_ids), "kept": len(keep_ids)}
