# Copyright (c) 2026 John Beimfohr. All rights reserved.
from __future__ import annotations

import json
import sys
import time
from typing import Any

from .config import Settings


def trace_event(settings: Settings, event: str, payload: dict[str, Any]) -> None:
    """Emit one JSON line to stderr when LCP_TRACE=1."""

    if not settings.trace_enabled:
        return
    rec: dict[str, Any] = {"ts": time.time(), "event": event, **payload}
    sys.stderr.write(json.dumps(rec, default=str, ensure_ascii=False) + "\n")
    sys.stderr.flush()


def distributed_trace_event(settings: Settings, event: str, payload: dict[str, Any]) -> None:
    """Emit one JSON line to stderr when LCP_DISTRIBUTED_TRACE=1."""

    if not getattr(settings, "distributed_trace", False):
        return
    rec: dict[str, Any] = {"ts": time.time(), "event": event, **payload}
    sys.stderr.write(json.dumps(rec, default=str, ensure_ascii=False) + "\n")
    sys.stderr.flush()
