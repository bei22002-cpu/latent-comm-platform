from __future__ import annotations

from pathlib import Path

from latent_comm_platform.model_effect_cache import ModelEffectCache


def test_model_effect_cache_roundtrip(tmp_path: Path) -> None:
    p = tmp_path / "model_cache.sqlite"
    c = ModelEffectCache(p)
    k = c.cache_key(effect_fingerprint="f" * 8, replay_mode="record", schema_version="1")
    assert c.get(key=k) is None
    c.put(key=k, value={"response_text": "x", "response_fingerprint": "y"})
    got = c.get(key=k)
    assert got is not None
    assert got.get("response_text") == "x"
    assert got.get("response_fingerprint") == "y"
