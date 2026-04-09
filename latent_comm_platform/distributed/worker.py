from __future__ import annotations

import traceback
from typing import Any

from ..config import get_settings
from ..crp_bytecode import bytecode_sha256, decode_bytecode, validate_bytecode
from ..crp_executor import CRPExecutionEngine, ExecutionContext, ExecutionResult
from ..crp_vm import CRPVM, VMRunConfig, VMSandboxLimits
from ..protocol import CRPPacket, StateDiff
from ..vm_jit import compile_bytecode_to_fn
from .merge import result_identity_hash
from .binary_protocol import BinaryProtocolError, MessageType, decode_message as decode_message_bin, encode_message as encode_message_bin
from .state_diff_binary import encode_state_diff_binary
from .work_unit import WorkUnit, check_work_unit_compatibility, decode_work_unit_binary, host_contract_from_settings


def execute_work_unit(wu: WorkUnit, worker_id: str, *, local_l2_hit: bool = False) -> dict[str, Any]:
    if bytecode_sha256(wu.bytecode) != wu.bytecode_sha256:
        raise ValueError("bytecode_sha256 mismatch")

    settings = get_settings()
    check_work_unit_compatibility(host_contract_from_settings(settings), wu)
    validate_bytecode(
        wu.bytecode,
        max_instructions=int(wu.sandbox.get("max_instructions", 4096)),
        typed_args=settings.vm_bytecode_typed_args,
        typed_args_strict_extra=settings.vm_bytecode_typed_strict_extra,
    )

    plan_fp = str(wu.parent.get("plan_fp", ""))
    ctx = ExecutionContext(
        task_id=wu.task_id,
        plan_fingerprint=plan_fp,
        extra={"worker_id": worker_id, "node_id": wu.node_id},
    )

    eng = CRPExecutionEngine()
    er: ExecutionResult
    trace_steps = 0

    if wu.execution_mode == "engine":
        atoms = decode_bytecode(wu.bytecode)
        er = eng.execute(CRPPacket(atoms=atoms), ctx)
    elif wu.execution_mode == "jit":
        er = compile_bytecode_to_fn(wu.bytecode, eng)(ctx)
    else:
        limits = VMSandboxLimits(
            max_instructions=int(wu.sandbox.get("max_instructions", 4096)),
            timeout_sec=float(wu.sandbox.get("timeout_sec", 5.0)),
            max_memory_estimate=int(wu.sandbox.get("max_memory_estimate", 2_000_000)),
        )
        vm = CRPVM(engine=eng, limits=limits)
        cfg = VMRunConfig(
            register_mode=settings.vm_register_mode,
            use_typed_registers=settings.vm_typed_registers,
            bytecode_typed_args=settings.vm_bytecode_typed_args,
            bytecode_typed_args_strict_extra=settings.vm_bytecode_typed_strict_extra,
            validate_bytecode=False,
            vm_cache=None,
            profiler=None,
            jit_enabled=False,
        )
        er = vm.run(wu.bytecode, ctx, config=cfg)
        trace_steps = len(vm.instruction_trace)

    fragment = {
        "branch": wu.node_id,
        "plan_fp": plan_fp,
        "status": "ok" if er.outcome.get("status") != "unhandled" else "unhandled",
    }

    merge_order = sorted([wu.node_id])
    ident = result_identity_hash(
        work_unit_fingerprint=wu.correlation_id,
        worker_id=worker_id,
        bytecode_sha256=wu.bytecode_sha256,
        merge_order=merge_order,
        outcome_status=str(er.outcome.get("status", "")),
        state_diff_dump=er.state_diff.model_dump(),
        schema_versions={
            "register_schema_version": wu.register_schema_version,
            "state_schema_version": wu.state_schema_version,
            "bytecode_schema_version": wu.bytecode_schema_version,
            "work_unit_schema_version": wu.work_unit_schema_version,
        },
    )

    return {
        "node_id": wu.node_id,
        "correlation_id": wu.correlation_id,
        "worker_id": worker_id,
        "state_diff": er.state_diff.model_dump(),
        "outcome": dict(er.outcome),
        "out_atoms": [{"op": a.op.value, "args": a.args, "w": a.w} for a in er.out_atoms],
        "fragment": fragment,
        "metrics": {
            "handled": er.handled,
            "handler_key": er.handler_key,
            "local_cache_hit": local_l2_hit,
        },
        "trace_summary": {"instruction_steps": trace_steps},
        "replay_identity_hash": ident,
    }


def _encode_task_result_binary(out: dict[str, Any]) -> dict[str, Any]:
    """
    Convert worker result dict into a transport payload: keep only typed-safe fields and
    encode `state_diff` compactly as bytes.
    """

    sd = StateDiff.model_validate(out.get("state_diff") or {})
    return {
        "assignment_id": str(out.get("assignment_id", "")),
        "node_id": str(out.get("node_id", "")),
        "correlation_id": str(out.get("correlation_id", "")),
        "worker_id": str(out.get("worker_id", "")),
        "state_diff_bin": encode_state_diff_binary(sd),
        "outcome": dict(out.get("outcome") or {}),
        "out_atoms": list(out.get("out_atoms") or []),
        "fragment": dict(out.get("fragment") or {}),
        "metrics": dict(out.get("metrics") or {}),
        "trace_summary": dict(out.get("trace_summary") or {}),
        "replay_identity_hash": str(out.get("replay_identity_hash", "")),
    }


def worker_loop(worker_id: str, cmd_queue, result_queue, trace: bool) -> None:
    """Blocking loop for a worker process (importable entrypoint for ``spawn``)."""

    # Idempotency: keep last result per assignment id (in-memory, per process).
    assignment_cache: dict[str, bytes] = {}
    while True:
        raw = cmd_queue.get()
        if raw is None:
            break
        try:
            mt, p, _flags = decode_message_bin(raw)
            if mt != MessageType.TASK_ASSIGN:
                continue
            assignment_id = str(p.get("assignment_id", ""))
            if assignment_id and assignment_id in assignment_cache:
                result_queue.put((worker_id, assignment_cache[assignment_id]))
                continue
            wu = decode_work_unit_binary(bytes(p.get("work_unit_bin") or b""))
            out = execute_work_unit(wu, worker_id)
            out = {**out, "assignment_id": assignment_id}
            msg = encode_message_bin(MessageType.TASK_RESULT, _encode_task_result_binary(out))
            if assignment_id:
                assignment_cache[assignment_id] = msg
            result_queue.put((worker_id, msg))
        except Exception as e:
            cid = ""
            try:
                mt, p, _flags = decode_message_bin(raw)
                cid = str(p.get("correlation_id", ""))
            except Exception:
                pass
            result_queue.put(
                (
                    worker_id,
                    encode_message_bin(
                        MessageType.TASK_FAIL,
                        {
                            "correlation_id": cid,
                            "assignment_id": str(locals().get("assignment_id", "")),
                            "error": type(e).__name__,
                            "detail": str(e)[:200],
                            "tb": traceback.format_exc()[-800:],
                        },
                    ),
                )
            )


def distributed_worker_main(args: tuple[str, Any, Any, bool]) -> None:
    """Picklable entry: (worker_id, cmd_q, result_q, trace)."""

    wid, cmd_q, res_q, trace = args
    worker_loop(wid, cmd_q, res_q, trace)
