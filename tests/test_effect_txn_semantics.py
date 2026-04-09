from __future__ import annotations

from latent_comm_platform.effect_txn import EffectTransaction


def test_effect_txn_commit_and_rollback() -> None:
    tx = EffectTransaction(txn_id="t1")
    tx.add_effect({"effect_id": "e1"})
    assert tx.status == "open"
    tx.commit()
    assert tx.status == "committed"

    tx2 = EffectTransaction(txn_id="t2")
    tx2.add_effect({"effect_id": "e2"})
    tx2.rollback()
    assert tx2.status == "rolled_back"

