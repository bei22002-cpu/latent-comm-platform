from __future__ import annotations

from pathlib import Path

import pytest

from latent_comm_platform.distributed.leader_state import LeaderState, LeaderStateError


def test_standby_cannot_claim_ownership(tmp_path: Path) -> None:
    jp = tmp_path / "cp.journal"
    s = LeaderState.open_or_refuse(journal_path=jp, coordinator_id="c1", role="standby", epoch=1)
    assert s.role == "standby"
    assert not s.ownership_path.exists()


def test_leader_ownership_refuses_ambiguity(tmp_path: Path) -> None:
    jp = tmp_path / "cp.journal"
    l1 = LeaderState.open_or_refuse(journal_path=jp, coordinator_id="c1", role="leader", epoch=1)
    assert l1.ownership_path.exists()
    with pytest.raises(LeaderStateError):
        LeaderState.open_or_refuse(journal_path=jp, coordinator_id="c2", role="leader", epoch=1)


def test_epoch_changes_on_takeover(tmp_path: Path) -> None:
    jp = tmp_path / "cp.journal"
    l1 = LeaderState.open_or_refuse(journal_path=jp, coordinator_id="c1", role="leader", epoch=1)
    l2 = l1.take_over(new_epoch=2)
    assert l2.epoch == 2

