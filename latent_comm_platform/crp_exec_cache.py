# Copyright (c) 2026 John Beimfohr. All rights reserved.
from __future__ import annotations

import hashlib
import json

from .crp_executor import ExecutionContext
from .protocol import CRPPacket, Intent, StateDiff


def execution_cache_fingerprint(
    *,
    schema_version: str,
    pkt: CRPPacket,
    intent: Intent,
    task_id: str,
    state_diff: StateDiff | None,
) -> str:
    """
    Versioned cache key: SHA-256(schema_version | stable_packet_fingerprint_hex).

    Bump ``schema_version`` (via Settings / LCP_CRP_EXEC_CACHE_SCHEMA) when CRP execution
    semantics change so stale cache entries are not reused.
    """

    inner_hex = pkt.fingerprint_stable(intent=intent, task_id=task_id, state_diff=state_diff)
    payload = f"{schema_version}|{inner_hex}".encode("utf-8")
    return hashlib.sha256(payload).hexdigest()


def execution_context_signature(ctx: ExecutionContext) -> str:
    extra = json.dumps(ctx.extra, sort_keys=True, separators=(",", ":"))
    return hashlib.sha256(f"{ctx.task_id}|{ctx.plan_fingerprint}|{extra}".encode("utf-8")).hexdigest()


def execution_cache_fingerprint_vm(
    *,
    schema_version: str,
    bytecode_sha256_hex: str,
    task_id: str,
    context_signature: str | None = None,
) -> str:
    """
    Versioned execution cache key derived from compiled bytecode (not raw atoms).

    Changing CRP atoms but preserving bytecode still hits the same cache entry.
    Optional ``context_signature`` scopes cache to execution context extras.
    """

    if context_signature:
        payload = f"{schema_version}|vm|{bytecode_sha256_hex}|{task_id}|{context_signature}".encode("utf-8")
    else:
        payload = f"{schema_version}|vm|{bytecode_sha256_hex}|{task_id}".encode("utf-8")
    return hashlib.sha256(payload).hexdigest()
