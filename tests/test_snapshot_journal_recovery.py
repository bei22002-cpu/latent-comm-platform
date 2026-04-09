from __future__ import annotations

import json
from pathlib import Path

from latent_comm_platform.distributed.cache_directory import CacheDirectory
from latent_comm_platform.distributed.cluster_registry import WorkerCapabilities
from latent_comm_platform.distributed.cluster_snapshot import (
    create_runtime_snapshot,
    load_runtime_snapshot,
    recover_from_snapshot_and_journal,
)
from latent_comm_platform.distributed.membership import MembershipState


def test_snapshot_plus_journal_recovery_requeues_expired_leases(tmp_path: Path) -> None:
    ms = MembershipState()
    cd = CacheDirectory()
    ms.register_member(
        "w0",
        host="127.0.0.1",
        port=1,
        schema_bundle={},
        capabilities=WorkerCapabilities(),
        now_mono=1.0,
    )
    leases = {
        "a1": {"assignment_id": "a1", "worker_id": "w0", "lease_deadline_mono": 5.0, "retry_count": 0},
        "a2": {"assignment_id": "a2", "worker_id": "w0", "lease_deadline_mono": 0.5, "retry_count": 0},
    }
    snap_obj = create_runtime_snapshot(
        membership=ms,
        cache_directory=cd,
        leases=leases,
        retry_counters={},
        leader_epoch=3,
        coordinator_id="c0",
    )
    p = tmp_path / "snap.json"
    p.write_text(json.dumps(snap_obj, sort_keys=True), encoding="utf-8")

    loaded = load_runtime_snapshot(p)
    out = recover_from_snapshot_and_journal(
        snapshot_obj=loaded,
        journal_records=None,
        now_mono=1.0,
        lease_sec=2.0,
        max_retries=2,
    )
    assert out["leader_epoch"] == 3
    assert "a2" in out["assignments_requeued_on_recovery"]
    # a1 not expired at now=1.0
    assert "a1" not in out["assignments_requeued_on_recovery"]

