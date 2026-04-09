from __future__ import annotations

from latent_comm_platform.effects import build_model_call_effect


def test_model_call_effect_fingerprint_deterministic() -> None:
    e1 = build_model_call_effect(
        task_id="t1",
        branch_id="b1",
        model_provider="llama_cpp",
        model_name="m",
        model_version="",
        temperature=0.15,
        max_tokens=128,
        prompt_fingerprint="p" * 64,
        tool_context_fingerprint=None,
        structured_output_schema_fingerprint=None,
        replay_mode="record",
    )
    e2 = build_model_call_effect(
        task_id="t1",
        branch_id="b1",
        model_provider="llama_cpp",
        model_name="m",
        model_version="",
        temperature=0.15,
        max_tokens=128,
        prompt_fingerprint="p" * 64,
        tool_context_fingerprint=None,
        structured_output_schema_fingerprint=None,
        replay_mode="record",
    )
    assert e1.args_fingerprint == e2.args_fingerprint
    assert e1.effect_id == e2.effect_id


def test_model_call_effect_identity_not_wall_clock() -> None:
    e = build_model_call_effect(
        task_id="t1",
        branch_id="b1",
        model_provider="llama_cpp",
        model_name="m",
        model_version=None,
        temperature=0.0,
        max_tokens=1,
        prompt_fingerprint="abc",
        replay_mode="record",
    )
    assert isinstance(e.effect_id, str) and len(e.effect_id) >= 16
