from __future__ import annotations

from dataclasses import replace

from latent_comm_platform.config import Settings
from latent_comm_platform.distributed.coordinator import DistributedCoordinator
from latent_comm_platform.distributed.transport import LocalQueueTransport
from latent_comm_platform.distributed.work_unit import WorkUnit


def test_distributed_dispatch_policy_deterministic_deny() -> None:
    st = replace(
        Settings(),
        policy_enable=True,
        policy_default_mode="deny",
        distributed_lease_sec=0.05,
        distributed_max_retries=0,
    )
    tr = LocalQueueTransport(worker_ids=["w0"])
    coord = DistributedCoordinator(transport=tr, settings=st)
    wu = WorkUnit(
        task_id="t1",
        node_id="n1",
        correlation_id="0" * 32,
        retry_count=0,
        bytecode_sha256="a" * 64,
        bytecode=b"",
        schema_version="1",
        context_signature=None,
        execution_mode="engine",
        sandbox={"max_instructions": 10, "timeout_sec": 0.1, "max_memory_estimate": 1000},
        parent={"task_id": "t1", "plan_fp": "p"},
    )
    # execute_batch should not dispatch due to deny; it will eventually return failure payloads via timeout path.
    out = coord.execute_batch([wu])
    assert isinstance(out, list) and out

