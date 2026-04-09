from __future__ import annotations

import time
from dataclasses import replace
from typing import Any

from latent_comm_platform.config import Settings
from latent_comm_platform.crp_bytecode import bytecode_sha256, compile_atoms_to_bytecode
from latent_comm_platform.distributed.binary_protocol import MessageType
from latent_comm_platform.distributed.coordinator import DistributedCoordinator, DistributedMetrics
from latent_comm_platform.distributed.transport import Transport
from latent_comm_platform.distributed.work_unit import WorkUnit
from latent_comm_platform.protocol import CRPAtom, CRPOp


class FlakyRecvTransport(Transport):
    """
    Simulates a transport that returns no results until ``drop_count`` polls,
    then returns a synthetic success (models dropped packets / disconnected worker).
    """

    worker_ids: list[str]

    def __init__(
        self,
        worker_id: str = "w0",
        *,
        drop_recv: int | None = 5,
        correlation_id: str = "cid",
    ) -> None:
        self.worker_ids = [worker_id]
        self._drop_recv = drop_recv
        self._polls = 0
        self._correlation_id = correlation_id
        self.sent: list[tuple[str, object, dict[str, object]]] = []

    def send_message(self, worker_id: str, msg_type: object, payload: dict[str, Any]) -> None:
        self.sent.append((worker_id, msg_type, dict(payload)))

    def receive_message(self, timeout: float | None) -> tuple[str, object, dict[str, Any]] | None:
        self._polls += 1
        if self._drop_recv is None:
            return None
        if self._polls <= self._drop_recv:
            return None
        p = {
            "node_id": "n1",
            "correlation_id": self._correlation_id,
            "failure": False,
            "worker_id": "w0",
            "state_diff": {"added": {}, "updated": {}, "removed": []},
            "outcome": {"status": "ok"},
            "out_atoms": [],
            "fragment": {},
            "metrics": {},
            "trace_summary": {},
            "replay_identity_hash": "x",
        }
        return ("w0", MessageType.TASK_RESULT, p)

    def send_heartbeat(self, worker_id: str, payload: dict[str, Any]) -> None:
        pass

    def shutdown_worker(self, worker_id: str) -> None:
        pass


def test_no_response_until_retry_budget_exhausted_then_failure() -> None:
    bc = compile_atoms_to_bytecode([CRPAtom(op=CRPOp.OK, args={})])
    h = bytecode_sha256(bc)
    wu = WorkUnit(
        task_id="flaky",
        node_id="n1",
        bytecode_sha256=h,
        bytecode=bc,
        schema_version="1",
        context_signature=None,
        execution_mode="vm",
        sandbox={"max_instructions": 32, "timeout_sec": 5.0, "max_memory_estimate": 1000},
        retry_count=0,
        parent={},
    )
    st = replace(Settings(), distributed_lease_sec=0.05, distributed_max_retries=1)
    tr = FlakyRecvTransport(drop_recv=None, correlation_id=wu.correlation_id)
    coord = DistributedCoordinator(tr, st, cache_directory=None, metrics=DistributedMetrics())
    out = coord.execute_batch([wu])
    assert len(out) == 1
    assert out[0].get("failure")
    assert coord.metrics.work_unit_retries >= 1


def test_eventual_result_after_simulated_packet_loss() -> None:
    bc = compile_atoms_to_bytecode([CRPAtom(op=CRPOp.OK, args={"r": "1"})])
    h = bytecode_sha256(bc)
    wu = WorkUnit(
        task_id="flaky2",
        node_id="n1",
        bytecode_sha256=h,
        bytecode=bc,
        schema_version="1",
        context_signature=None,
        execution_mode="vm",
        sandbox={"max_instructions": 32, "timeout_sec": 5.0, "max_memory_estimate": 1000},
        retry_count=0,
        parent={},
    )
    st = replace(Settings(), distributed_lease_sec=0.05, distributed_max_retries=4)
    tr = FlakyRecvTransport(drop_recv=3, correlation_id=wu.correlation_id)
    coord = DistributedCoordinator(tr, st, cache_directory=None, metrics=DistributedMetrics())
    t0 = time.monotonic()
    out = coord.execute_batch([wu])
    assert time.monotonic() - t0 < 5.0
    assert len(out) == 1
    assert not out[0].get("failure")
