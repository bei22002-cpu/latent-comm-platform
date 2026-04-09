from __future__ import annotations

from latent_comm_platform.distributed.cluster_registry import ClusterRegistry, RegistrationCode, WorkerCapabilities
from latent_comm_platform.schema_versions import work_unit_host_bundle


def test_worker_registers_with_capabilities() -> None:
    reg = ClusterRegistry()
    reg.set_host_bundle(dict(work_unit_host_bundle()))
    code, detail = reg.register_worker(
        "w1",
        schema_bundle=dict(work_unit_host_bundle()),
        capabilities=WorkerCapabilities(vm=True, jit=False, bytecode_cache=True),
        cache_summary={"bytecode_hashes": ["abc"], "prefix_keys": ["p1"]},
    )
    assert code == RegistrationCode.OK
    assert detail == ""
    assert reg.workers["w1"].registered is True
    assert reg.workers["w1"].capabilities.bytecode_cache is True


def test_registry_heartbeat_updates_last_seen() -> None:
    reg = ClusterRegistry()
    reg.set_host_bundle(dict(work_unit_host_bundle()))
    reg.register_worker(
        "w1",
        schema_bundle=dict(work_unit_host_bundle()),
        capabilities=WorkerCapabilities(),
    )
    reg.heartbeat("w1")
    assert reg.workers["w1"].last_seen_mono > 0
