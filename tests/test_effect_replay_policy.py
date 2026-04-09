from __future__ import annotations

import pytest

from latent_comm_platform.effects import EffectKind, ReplayPolicy, classify_effect


def test_time_random_forbidden_on_replay_unless_recording() -> None:
    assert classify_effect(kind=EffectKind.TIME_READ, replay_mode="replay") == ReplayPolicy.FORBIDDEN_ON_REPLAY
    assert classify_effect(kind=EffectKind.RANDOM_READ, replay_mode="replay") == ReplayPolicy.FORBIDDEN_ON_REPLAY
    assert classify_effect(kind=EffectKind.TIME_READ, replay_mode="record") == ReplayPolicy.RECORD_AND_REPLAY


def test_pure_reexec_allowed() -> None:
    assert classify_effect(kind=EffectKind.PURE, replay_mode="strict") == ReplayPolicy.REEXECUTE_ALLOWED

