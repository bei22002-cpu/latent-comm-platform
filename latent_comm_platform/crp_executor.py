# Copyright (c) 2026 John Beimfohr. All rights reserved.
from __future__ import annotations

from dataclasses import dataclass, field
from typing import Any, Callable

from .protocol import CRPAtom, CRPPacket, CRPOp, StateDiff

Handler = Callable[[dict[str, Any], "ExecutionContext"], dict[str, Any]]


@dataclass
class ExecutionContext:
    task_id: str
    plan_fingerprint: str
    extra: dict[str, Any] = field(default_factory=dict)


@dataclass
class ExecutionResult:
    handled: bool
    outcome: dict[str, Any]
    state_diff: StateDiff
    out_atoms: list[CRPAtom]
    need_llm: bool
    handler_key: str | None = None


class CRPExecutionEngine:
    """
    Deterministic CRP interpreter: map symbolic ACTION/TARGET (and peers) to Python callables.
    """

    def __init__(self) -> None:
        self._handlers: dict[tuple[str, str], Handler] = {}
        self._register_defaults()

    def register_handler(self, action_verb: str, target_object: str, fn: Handler) -> None:
        self._handlers[(action_verb.upper(), target_object.upper())] = fn

    def _register_defaults(self) -> None:
        def _fastapi(sig: dict[str, Any], _ex: ExecutionContext) -> dict[str, Any]:
            return {
                "status": "ok",
                "artifacts": ["health_endpoint_spec"],
                "handler": "create_fastapi_endpoint",
            }

        def _file(sig: dict[str, Any], ex: ExecutionContext) -> dict[str, Any]:
            path = str(ex.extra.get("path") or "out/artifact.txt")
            return {"status": "ok", "artifacts": [path], "handler": "create_file"}

        def _noop_query(sig: dict[str, Any], _ex: ExecutionContext) -> dict[str, Any]:
            return {"status": "ok", "artifacts": [], "handler": "query"}

        self.register_handler("CREATE", "FASTAPI_ENDPOINT", _fastapi)
        self.register_handler("CREATE", "FILE", _file)
        self.register_handler("QUERY", "ARTIFACT", _noop_query)

    @staticmethod
    def extract_signals(atoms: list[CRPAtom]) -> dict[str, str]:
        sig: dict[str, str] = {}
        for a in atoms:
            if a.op == CRPOp.ACTION and "v" in a.args:
                sig["ACTION"] = str(a.args["v"]).upper()
            if a.op == CRPOp.TARGET and "v" in a.args:
                sig["TARGET"] = str(a.args["v"]).upper()
            if a.op == CRPOp.INTENT and "v" in a.args:
                sig["INTENT"] = str(a.args["v"]).upper()
        return sig

    def execute(self, pkt: CRPPacket, ctx: ExecutionContext) -> ExecutionResult:
        atoms = pkt.atoms
        sig = self.extract_signals(atoms)
        action = sig.get("ACTION", "")
        target = sig.get("TARGET", "")
        key = (action, target)
        fn = self._handlers.get(key)
        if fn is None:
            return ExecutionResult(
                handled=False,
                outcome={
                    "status": "unhandled",
                    "action": action,
                    "target": target,
                    "need_llm": True,
                    "handler_key": None,
                },
                state_diff=StateDiff(added={"executor": {"unhandled_key": f"{action}:{target}"}}),
                out_atoms=[
                    CRPAtom(op=CRPOp.FAIL, args={"q": "no_handler", "k": f"{action}:{target}"}, w=1.0)
                ],
                need_llm=True,
                handler_key=None,
            )
        payload = fn(dict(sig), ctx)
        payload = {**payload, "need_llm": False, "handler_key": f"{action}:{target}"}
        plan_fp = ctx.plan_fingerprint
        out_atoms = [
            CRPAtom(op=CRPOp.OK, args={"plan_fp": plan_fp, "h": payload.get("handler", "fn")}, w=1.0),
            CRPAtom(
                op=CRPOp.TOOL,
                args={"t": "spec", "k": "_".join(payload.get("artifacts") or ["ok"])[:40]},
                w=0.8,
            ),
        ]
        return ExecutionResult(
            handled=True,
            outcome={"plan_fp": plan_fp, **payload},
            state_diff=StateDiff(added={"result": {"plan_fp": plan_fp, **payload}}),
            out_atoms=out_atoms,
            need_llm=False,
            handler_key=f"{action}:{target}",
        )
