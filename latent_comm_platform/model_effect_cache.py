# Copyright (c) 2026 John Beimfohr. All rights reserved.
from __future__ import annotations

import json
import sqlite3
from dataclasses import dataclass
from pathlib import Path
from typing import Any


@dataclass
class ModelEffectCache:
    path: Path

    def __post_init__(self) -> None:
        self.path.parent.mkdir(parents=True, exist_ok=True)
        with sqlite3.connect(str(self.path)) as con:
            con.execute(
                """
                CREATE TABLE IF NOT EXISTS model_effect_cache (
                  key TEXT PRIMARY KEY,
                  value_json TEXT NOT NULL
                )
                """
            )
            con.commit()

    @staticmethod
    def cache_key(*, effect_fingerprint: str, replay_mode: str, schema_version: str = "1") -> str:
        return f"{schema_version}|{replay_mode}|{effect_fingerprint}"

    def get(self, *, key: str) -> dict[str, Any] | None:
        with sqlite3.connect(str(self.path)) as con:
            cur = con.execute("SELECT value_json FROM model_effect_cache WHERE key = ?", (str(key),))
            row = cur.fetchone()
            if not row:
                return None
            try:
                v = json.loads(row[0])
                return dict(v) if isinstance(v, dict) else None
            except Exception:
                return None

    def put(self, *, key: str, value: dict[str, Any]) -> None:
        # Deterministic JSON encoding for durable cache values.
        blob = json.dumps(value, sort_keys=True, separators=(",", ":"))
        with sqlite3.connect(str(self.path)) as con:
            con.execute(
                "INSERT OR REPLACE INTO model_effect_cache(key, value_json) VALUES(?, ?)",
                (str(key), blob),
            )
            con.commit()

