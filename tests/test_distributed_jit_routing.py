from __future__ import annotations

from dataclasses import replace

from latent_comm_platform.config import Settings
from latent_comm_platform.crp_bytecode import compile_atoms_to_bytecode, bytecode_sha256
from latent_comm_platform.distributed.cache_directory import CacheDirectory
from latent_comm_platform.distributed.coordinator import DistributedCoordinator, DistributedMetrics
from latent_comm_platform.distributed.membership import MembershipState
from latent_comm_platform.distributed.transport import Transport
from latent_comm_platform.distributed.work_unit import WorkUnit
from latent_comm_platform.protocol import CRPAtom, CRPOp
from latent_comm_platform.distributed.cluster_registry import WorkerCapabilities


class _NoopTransport(Transport):
    def __init__(self, ids):
        self.worker_ids = list(ids)

    def send_message(self, worker_id, msg_type, payload):
        return None

    def receive_message(self, timeout):
        return None

    def send_heartbeat(self, worker_id, payload):
        return None

    def shutdown_worker(self, worker_id):
        return None


def test_routing_prefers_verified_jit_hot_worker_over_cold() -> None:
    st = replace(Settings(), distributed_route_warm_cache=True)
    tr = _NoopTransport(["w0", "w1"])
    cd = CacheDirectory()
    ms = MembershipState()
    caps = WorkerCapabilities()
    for wid, port in [("w0", 1), ("w1", 2)]:
        ms.register_member(wid, host="h", port=port, schema_bundle={}, capabilities=caps, now_mono=1.0)
        ms.activate_member(wid, now_mono=2.0)

    coord = DistributedCoordinator(tr, st, cache_directory=cd, metrics=DistributedMetrics(), membership=ms)
    bc = compile_atoms_to_bytecode([CRPAtom(op=CRPOp.OK, args={"x": "1"})])
    h = bytecode_sha256(bc)
    cd.merge_cache_summary("w1", version=1, bytecode_hashes=[], prefix_keys=[], jit_hot_hashes=[h], jit_verified_hashes=[h], now_mono=1.0)

    wu = WorkUnit(
        task_id="t",
        node_id="n",
        bytecode_sha256=h,
        bytecode=bc,
        schema_version="1",
        context_signature=None,
        execution_mode="vm",
        sandbox={"max_instructions": 64, "timeout_sec": 10.0, "max_memory_estimate": 2_000_000},
        retry_count=0,
        parent={},
        correlation_id="a" * 32,
    )
    assert coord.route_work_unit(wu) == "w1"

