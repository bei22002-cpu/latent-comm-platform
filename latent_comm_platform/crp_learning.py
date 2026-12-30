# Copyright (c) 2026 John Beimfohr. All rights reserved.
from __future__ import annotations

import json
import time
from dataclasses import dataclass
from pathlib import Path
from typing import Any

import aiosqlite
import numpy as np

from .embed import cosine_sim, dequantize_f16, quantize_f16
from .embeddings.base import EmbeddingProvider
from .protocol import CRPAtom, CRPPacket, CRPOp, Intent, StateDiff

LEARNING_SCHEMA = """
CREATE TABLE IF NOT EXISTS crp_patterns (
  id INTEGER PRIMARY KEY AUTOINCREMENT,
  created_at REAL NOT NULL,
  fingerprint TEXT NOT NULL UNIQUE,
  atom_ops_json TEXT NOT NULL,
  emb_f16 BLOB NOT NULL,
  emb_dim INTEGER NOT NULL,
  success_count INTEGER NOT NULL DEFAULT 0,
  fail_count INTEGER NOT NULL DEFAULT 0,
  avg_latency_ms REAL,
  avg_atoms REAL,
  avg_bytes REAL
);
CREATE INDEX IF NOT EXISTS idx_crp_fp ON crp_patterns(fingerprint);
"""


def _atoms_to_json(atoms: list[CRPAtom]) -> str:
    return json.dumps([{"op": a.op.value, "args": a.args, "w": a.w} for a in atoms], separators=(",", ":"))


def _atoms_from_json(s: str) -> list[CRPAtom]:
    raw = json.loads(s)
    out: list[CRPAtom] = []
    for item in raw:
        if isinstance(item, dict) and "op" in item:
            out.append(
                CRPAtom(
                    op=CRPOp(item["op"]),
                    args=dict(item.get("args", item.get("a", {}))),
                    w=float(item.get("w", 1.0)),
                )
            )
    return out


@dataclass(frozen=True)
class CRPLearningStore:
    db_path: Path
    embedder: EmbeddingProvider

    async def init(self) -> None:
        async with aiosqlite.connect(self.db_path) as db:
            await db.executescript(LEARNING_SCHEMA)
            for stmt in (
                "ALTER TABLE crp_patterns ADD COLUMN best_atoms_json TEXT",
                "ALTER TABLE crp_patterns ADD COLUMN best_success_ratio REAL",
            ):
                try:
                    await db.execute(stmt)
                except Exception:
                    pass
            await db.commit()

    def _ops_json(self, pkt: CRPPacket) -> str:
        return json.dumps([a.op.value for a in pkt.atoms], separators=(",", ":"))

    async def _update_best_variant(
        self,
        fp: str,
        *,
        atoms: list[CRPAtom],
        atom_count: int,
        success: bool,
    ) -> None:
        if not success:
            return
        ser = _atoms_to_json(atoms)
        async with aiosqlite.connect(self.db_path) as db:
            cur = await db.execute(
                "SELECT best_atoms_json, success_count, fail_count FROM crp_patterns WHERE fingerprint = ?",
                (fp,),
            )
            row = await cur.fetchone()
            if row is None:
                return
            best_prev, sc, fc = row[0], int(row[1] or 0), int(row[2] or 0)
            ratio = float(sc) / float(max(1, sc + fc))
            prev_len = len(_atoms_from_json(best_prev)) if best_prev else 9999
            if best_prev is None or atom_count < prev_len:
                await db.execute(
                    "UPDATE crp_patterns SET best_atoms_json = ?, best_success_ratio = ? WHERE fingerprint = ?",
                    (ser, ratio, fp),
                )
                await db.commit()

    async def record_outcome(
        self,
        *,
        pkt: CRPPacket,
        success: bool,
        latency_ms: float,
        atom_count: int,
        packet_bytes: int,
        intent: Intent = Intent.memory,
        task_id: str = "",
        state_diff: StateDiff | None = None,
    ) -> None:
        fp = pkt.fingerprint_stable(
            intent=intent,
            task_id=task_id or "__global__",
            state_diff=state_diff,
        )
        emb = self.embedder.encode_structured(pkt.atoms)
        emb_f16 = quantize_f16(emb.astype(np.float32))
        now = time.time()
        async with aiosqlite.connect(self.db_path) as db:
            cur = await db.execute(
                "SELECT id, success_count, fail_count FROM crp_patterns WHERE fingerprint = ?",
                (fp,),
            )
            row = await cur.fetchone()
            if row is None:
                await db.execute(
                    """
                    INSERT INTO crp_patterns
                    (created_at, fingerprint, atom_ops_json, emb_f16, emb_dim, success_count, fail_count, avg_latency_ms, avg_atoms, avg_bytes)
                    VALUES (?, ?, ?, ?, ?, ?, ?, ?, ?, ?)
                    """,
                    (
                        now,
                        fp,
                        self._ops_json(pkt),
                        emb_f16,
                        int(emb.shape[0]),
                        1 if success else 0,
                        0 if success else 1,
                        float(latency_ms),
                        float(atom_count),
                        float(packet_bytes),
                    ),
                )
            else:
                sid = int(row[0])
                sc = int(row[1]) + (1 if success else 0)
                fc = int(row[2]) + (0 if success else 1)
                await db.execute(
                    "UPDATE crp_patterns SET success_count=?, fail_count=?, avg_latency_ms=?, avg_atoms=?, avg_bytes=? WHERE id=?",
                    (sc, fc, float(latency_ms), float(atom_count), float(packet_bytes), sid),
                )
            await db.commit()

        await self._update_best_variant(fp, atoms=list(pkt.atoms), atom_count=atom_count, success=success)

    async def find_similar(self, pkt: CRPPacket, top_k: int = 3) -> list[dict[str, Any]]:
        q = self.embedder.encode_structured(pkt.atoms).astype(np.float32)
        async with aiosqlite.connect(self.db_path) as db:
            cur = await db.execute(
                "SELECT fingerprint, atom_ops_json, emb_f16, success_count, fail_count, avg_latency_ms FROM crp_patterns"
            )
            rows = await cur.fetchall()
        scored: list[tuple[float, dict[str, Any]]] = []
        for fp, ops_j, emb_b, sc, fc, lat in rows:
            emb = dequantize_f16(emb_b)
            sim = cosine_sim(q, emb)
            scored.append(
                (
                    float(sim),
                    {
                        "fingerprint": fp,
                        "ops": json.loads(ops_j),
                        "success": sc,
                        "fail": fc,
                        "avg_latency_ms": lat,
                    },
                )
            )
        scored.sort(key=lambda x: x[0], reverse=True)
        return [d for _, d in scored[:top_k]]

    async def fetch_best_atoms(self, fingerprint: str) -> list[CRPAtom] | None:
        async with aiosqlite.connect(self.db_path) as db:
            cur = await db.execute(
                "SELECT best_atoms_json FROM crp_patterns WHERE fingerprint = ?",
                (fingerprint,),
            )
            row = await cur.fetchone()
        if row is None or not row[0]:
            return None
        try:
            return _atoms_from_json(row[0])
        except (json.JSONDecodeError, KeyError, ValueError):
            return None

    async def suggest_prioritized_packet(
        self,
        pkt: CRPPacket,
        *,
        min_samples: int = 2,
        min_success_ratio: float = 0.55,
        max_similarity_scan: int = 8,
    ) -> CRPPacket | None:
        """
        Retrieve a shorter high-performing atom sequence from near neighbors (no retraining).
        """
        sims = await self.find_similar(pkt, top_k=max_similarity_scan)
        for s in sims:
            sc, fc = int(s["success"]), int(s["fail"])
            if sc + fc < min_samples:
                continue
            if sc / (sc + fc) < min_success_ratio:
                continue
            atoms = await self.fetch_best_atoms(s["fingerprint"])
            if atoms and len(atoms) < len(pkt.atoms) and len(atoms) > 0:
                return CRPPacket(version="crp-0.1", atoms=atoms)
        return None
