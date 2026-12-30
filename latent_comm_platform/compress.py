# Copyright (c) 2026 John Beimfohr. All rights reserved.
from __future__ import annotations

import json
import zlib
from dataclasses import dataclass
from typing import Any


@dataclass(frozen=True)
class Compressor:
    level: int = 6

    def dumps_json(self, obj: Any) -> bytes:
        raw = json.dumps(obj, ensure_ascii=False, separators=(",", ":"), sort_keys=True).encode("utf-8")
        return zlib.compress(raw, level=self.level)

    def loads_json(self, b: bytes) -> Any:
        raw = zlib.decompress(b)
        return json.loads(raw.decode("utf-8"))

