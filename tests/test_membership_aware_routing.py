from __future__ import annotations

from dataclasses import replace

from latent_comm_platform.config import Settings
from latent_comm_platform.crp_bytecode import bytecode_sha256, compile_atoms_to_bytecode
from latent_comm_platform.distributed.cache_directory import CacheDirectory
from latent_comm_platform.distributed.cluster_registry import WorkerCapabilities
from latent_comm_platform.distributed.coordinator import DistributedCoordinator, DistributedMetrics
from latent_comm_platform.distributed.membership import MembershipState
from latent_comm_platform.distributed.transport import Transport
from latent_comm_platform.distributed.work_unit import WorkUnit
from latent_comm_platform.protocol import CRPAtom, CRPOp


class _StaticTransport(Transport):
    def __init__(self, worker_ids: list[str]):
        self.worker_ids = list(worker_ids)
        self.sent: list[tuple[str, str]] = []

    def send_message(self, worker_id: str, msg_type, payload: dict[str, object]) -> None:
        self.sent.append((worker_id, str(payload.get("correlation_id", ""))))

    def receive_message(self, timeout: float | None) -> tuple[str, object, dict[str, object]] | None:
        return None

    def send_heartbeat(self, worker_id: str, payload: dict[str, object]) -> None:
        return None

    def shutdown_worker(self, worker_id: str) -> None:
        return None


def _wu(cid: str, bytecode: bytes) -> WorkUnit:
    return WorkUnit(
        task_id="t",
        node_id=cid,
        bytecode_sha256=bytecode_sha256(bytecode),
        bytecode=bytecode,
        schema_version="1",
        context_signature=None,
        execution_mode="vm",
        sandbox={"max_instructions": 64, "timeout_sec": 10.0, "max_memory_estimate": 2_000_000},
        retry_count=0,
        parent={"plan_fp": "abc123def456"},
        correlation_id=cid,
    )


def test_membership_aware_routing_ignores_offline_and_draining() -> None:
    st = replace(Settings(), distributed_route_warm_cache=True)
    tr = _StaticTransport(["w0", "w1", "w2"])
    cd = CacheDirectory()
    ms = MembershipState()
    caps = WorkerCapabilities(bytecode_cache=True, prefix_cache=True)

    ms.register_member("w0", host="h", port=1, schema_bundle={}, capabilities=caps, now_mono=1.0)
    ms.register_member("w1", host="h", port=2, schema_bundle={}, capabilities=caps, now_mono=1.0)
    ms.register_member("w2", host="h", port=3, schema_bundle={}, capabilities=caps, now_mono=1.0)
    ms.activate_member("w0", now_mono=2.0)
    ms.activate_member("w1", now_mono=2.0)
    ms.activate_member("w2", now_mono=2.0)
    ms.mark_member_draining("w1")
    ms.mark_member_offline("w2")

    coord = DistributedCoordinator(tr, st, cache_directory=cd, metrics=DistributedMetrics(), membership=ms)

    bc = compile_atoms_to_bytecode([CRPAtom(op=CRPOp.OK, args={"x": "1"})])
    h = bytecode_sha256(bc)
    # Advertise warm cache only on draining/offline workers; routing must pick active w0.
    cd.merge_cache_summary("w1", version=1, bytecode_hashes=[h], prefix_keys=["abc123def456"], jit_hot_hashes=[], now_mono=1.0)
    cd.merge_cache_summary("w2", version=1, bytecode_hashes=[h], prefix_keys=["abc123def456"], jit_hot_hashes=[], now_mono=1.0)

    chosen = coord.route_work_unit(_wu("0" * 32, bc))
    assert chosen == "w0"


def test_routing_tie_break_is_deterministic() -> None:
    st = replace(Settings(), distributed_route_warm_cache=True)
    tr = _StaticTransport(["wa", "wb"])
    cd = CacheDirectory()
    ms = MembershipState()
    caps = WorkerCapabilities(bytecode_cache=True, prefix_cache=False)
    for wid, port in [("wa", 1), ("wb", 2)]:
        ms.register_member(wid, host="h", port=port, schema_bundle={}, capabilities=caps, now_mono=1.0)
        ms.activate_member(wid, now_mono=2.0)

    coord = DistributedCoordinator(tr, st, cache_directory=cd, metrics=DistributedMetrics(), membership=ms)
    bc = compile_atoms_to_bytecode([CRPAtom(op=CRPOp.OK, args={"x": "1"})])
    h = bytecode_sha256(bc)
    cd.merge_cache_summary("wa", version=1, bytecode_hashes=[h], prefix_keys=[], jit_hot_hashes=[], now_mono=1.0)
    cd.merge_cache_summary("wb", version=1, bytecode_hashes=[h], prefix_keys=[], jit_hot_hashes=[], now_mono=1.0)

    # Both equally warm => lexicographic tie-break
    assert coord.route_work_unit(_wu("a" * 32, bc)) == "wa"

