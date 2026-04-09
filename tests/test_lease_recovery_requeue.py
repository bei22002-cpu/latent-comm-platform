from __future__ import annotations

from latent_comm_platform.distributed.cluster_snapshot import recover_from_snapshot_and_journal


def test_expired_leases_requeued_and_retry_preserved() -> None:
    snap = {
        "members": {},
        "cache_directory": {},
        "host_schema_bundle": {},
        "runtime": {
            "leader_epoch": 1,
            "coordinator_id": "c0",
            "leases": {
                "a1": {"assignment_id": "a1", "worker_id": "w0", "lease_deadline_mono": 0.0, "retry_count": 1},
            },
            "retry_counters": {},
        },
    }
    out = recover_from_snapshot_and_journal(
        snapshot_obj=snap,
        journal_records=None,
        now_mono=10.0,
        lease_sec=3.0,
        max_retries=5,
    )
    assert out["assignments_requeued_on_recovery"] == ["a1"]
    assert out["leases"]["a1"]["retry_count"] == 2
    assert out["leases"]["a1"]["lease_deadline_mono"] == 13.0

