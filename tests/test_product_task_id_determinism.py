from __future__ import annotations

from latent_comm_platform.product.cli import _sha256_hex  # type: ignore


def test_task_id_hash_helper_deterministic() -> None:
    assert _sha256_hex("x") == _sha256_hex("x")

