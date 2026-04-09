from __future__ import annotations

from latent_comm_platform.distributed.cache_directory import CacheDirectory
from latent_comm_platform.distributed.cluster_registry import WorkerCapabilities
from latent_comm_platform.distributed.cluster_snapshot import ClusterSnapshot
from latent_comm_platform.distributed.membership import MembershipState


def test_cluster_snapshot_restore_is_advisory_offline_until_handshake(tmp_path) -> None:
    ms = MembershipState()
    cd = CacheDirectory()
    caps = WorkerCapabilities(bytecode_cache=True, prefix_cache=True)
    ms.register_member("w0", host="127.0.0.1", port=1, schema_bundle={"x": "1"}, capabilities=caps, now_mono=1.0)
    ms.activate_member("w0", now_mono=2.0)
    ms.assign("w0", "cid1")
    cd.merge_cache_summary("w0", version=3, bytecode_hashes=["h1"], prefix_keys=["p1"], jit_hot_hashes=["h1"], now_mono=2.0)

    snap = ClusterSnapshot.from_state(membership=ms, cache_directory=cd, host_schema_bundle={"a": "1"})
    p = tmp_path / "snap.json"
    snap.save_path(p)

    ms2 = MembershipState()
    cd2 = CacheDirectory()
    loaded = ClusterSnapshot.load_path(p)
    assert loaded is not None
    loaded.apply(membership=ms2, cache_directory=cd2)

    m = ms2.get("w0")
    assert m is not None
    # Advisory: never comes back active without fresh handshake/heartbeat.
    assert m.status == "offline"
    assert cd2.worker_cache_versions.get("w0") == 3
    assert "h1" in cd2.worker_jit_hot.get("w0", frozenset())

