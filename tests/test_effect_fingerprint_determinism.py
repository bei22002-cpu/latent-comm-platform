from __future__ import annotations

from latent_comm_platform.effects import EffectKind, effect_fingerprint


def test_effect_fingerprint_is_deterministic() -> None:
    f1 = effect_fingerprint(kind=EffectKind.READ_EXTERNAL, target="db:get", args={"a": 1, "b": "x"})
    f2 = effect_fingerprint(kind=EffectKind.READ_EXTERNAL, target="db:get", args={"b": "x", "a": 1})
    assert f1 == f2

