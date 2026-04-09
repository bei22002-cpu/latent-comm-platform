from __future__ import annotations

from dataclasses import replace

from latent_comm_platform.config import Settings
from latent_comm_platform.distributed.binary_protocol import MessageType
from latent_comm_platform.distributed.coordinator import DistributedCoordinator, DistributedMetrics
from latent_comm_platform.distributed.transport import Transport
from latent_comm_platform.distributed.work_unit import WorkUnit
from latent_comm_platform.crp_bytecode import compile_atoms_to_bytecode, bytecode_sha256
from latent_comm_platform.protocol import CRPAtom, CRPOp


class DupResultTransport(Transport):
    def __init__(self):
        self.worker_ids = ["w0"]
        self.sent = []
        self._delivered = 0
        self._last_assignment_id = ""
        self._cid = ""

    def send_message(self, worker_id: str, msg_type: MessageType, payload: dict):
        self.sent.append((worker_id, msg_type, dict(payload)))
        self._last_assignment_id = str(payload.get("assignment_id", ""))
        self._cid = str(payload.get("correlation_id", ""))

    def receive_message(self, timeout: float | None):
        # deliver the same result twice
        if self._delivered >= 2:
            return None
        self._delivered += 1
        return (
            "w0",
            MessageType.TASK_RESULT,
            {
                "assignment_id": self._last_assignment_id,
                "correlation_id": self._cid,
                "node_id": "n1",
                "worker_id": "w0",
                "state_diff": {"added": {}, "updated": {}, "removed": []},
                "outcome": {"status": "ok"},
                "out_atoms": [],
                "fragment": {},
                "metrics": {},
                "trace_summary": {},
                "replay_identity_hash": "x",
            },
        )

    def send_heartbeat(self, worker_id: str, payload: dict):
        return None

    def shutdown_worker(self, worker_id: str) -> None:
        return None


def test_duplicate_result_is_idempotent_and_does_not_corrupt() -> None:
    st = replace(Settings(), distributed_assignment_dedupe=True, distributed_lease_sec=0.1, distributed_max_retries=0)
    tr = DupResultTransport()
    coord = DistributedCoordinator(tr, st, cache_directory=None, metrics=DistributedMetrics())
    bc = compile_atoms_to_bytecode([CRPAtom(op=CRPOp.OK, args={})])
    wu = WorkUnit(
        task_id="t",
        node_id="n1",
        bytecode_sha256=bytecode_sha256(bc),
        bytecode=bc,
        schema_version="1",
        context_signature=None,
        execution_mode="vm",
        sandbox={"max_instructions": 32, "timeout_sec": 5.0, "max_memory_estimate": 1000},
        retry_count=0,
        parent={},
    )
    out = coord.execute_batch([wu])
    assert len(out) == 1
    assert not out[0].get("failure")

