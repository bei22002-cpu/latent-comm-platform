from __future__ import annotations

from latent_comm_platform.effects import decide_model_call_replay_action


def test_model_effect_replay_prefers_recorded() -> None:
    a = decide_model_call_replay_action(
        replay_mode="replay",
        has_recorded_output=True,
        allow_reexecute=False,
        require_recorded_on_replay=True,
    )
    assert a == "use_recorded"


def test_model_effect_replay_fails_when_required_missing() -> None:
    a = decide_model_call_replay_action(
        replay_mode="replay",
        has_recorded_output=False,
        allow_reexecute=False,
        require_recorded_on_replay=True,
    )
    assert a == "fail_missing_recorded"


def test_model_effect_replay_allows_execute_when_permitted() -> None:
    a = decide_model_call_replay_action(
        replay_mode="replay",
        has_recorded_output=False,
        allow_reexecute=True,
        require_recorded_on_replay=True,
    )
    assert a == "execute"
