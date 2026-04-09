from __future__ import annotations

import json
from typing import Any

# Deterministic message kinds (no prose)
TASK_SUBMIT = "TASK_SUBMIT"
TASK_ASSIGN = "TASK_ASSIGN"
TASK_RESULT = "TASK_RESULT"
TASK_HEARTBEAT = "TASK_HEARTBEAT"
TASK_FAIL = "TASK_FAIL"
WORKER_REGISTER = "WORKER_REGISTER"
REGISTRATION_ACCEPT = "REGISTRATION_ACCEPT"
REGISTRATION_REJECT = "REGISTRATION_REJECT"
NETWORK_TRACE = "NETWORK_TRACE"
CACHE_QUERY = "CACHE_QUERY"
CACHE_HIT = "CACHE_HIT"
CACHE_MISS = "CACHE_MISS"
CACHE_SUMMARY_PUBLISH = "CACHE_SUMMARY_PUBLISH"
CACHE_SUMMARY_ACK = "CACHE_SUMMARY_ACK"
CACHE_SUMMARY_REQUEST = "CACHE_SUMMARY_REQUEST"
CACHE_SUMMARY_RESPONSE = "CACHE_SUMMARY_RESPONSE"
WORKER_HELLO = "WORKER_HELLO"
COORDINATOR_WELCOME = "COORDINATOR_WELCOME"


def _sort_keys(obj: Any) -> Any:
    if isinstance(obj, dict):
        return {str(k): _sort_keys(obj[k]) for k in sorted(obj.keys(), key=lambda x: str(x))}
    if isinstance(obj, list):
        return [_sort_keys(x) for x in obj]
    return obj


def encode_message(kind: str, payload: dict[str, Any]) -> bytes:
    body = {"k": kind, "p": _sort_keys(payload)}
    return json.dumps(body, separators=(",", ":"), sort_keys=True).encode("utf-8")


def decode_message(data: bytes) -> tuple[str, dict[str, Any]]:
    d = json.loads(data.decode("utf-8"))
    kind = str(d["k"])
    payload = dict(d["p"]) if isinstance(d.get("p"), dict) else {}
    return kind, _sort_keys(payload)
