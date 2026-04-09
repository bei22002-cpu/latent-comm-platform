from __future__ import annotations

from pathlib import Path

from latent_comm_platform.effect_log import EffectEventType, append_effect_event, load_effect_history, lookup_effect_by_id


def test_effect_log_append_and_lookup(tmp_path: Path) -> None:
    p = tmp_path / "effects.log"
    append_effect_event(p, EffectEventType.effect_declared, {"effect_id": "e1", "kind": "READ_EXTERNAL"})
    append_effect_event(p, EffectEventType.effect_started, {"effect_id": "e1"})
    append_effect_event(p, EffectEventType.effect_succeeded, {"effect_id": "e1", "output_ref": "blob:1"})
    hist = list(load_effect_history(p))
    assert len(hist) == 3
    rec = lookup_effect_by_id(p, "e1")
    assert rec is not None
    assert rec["event"] == "effect_succeeded"

