from __future__ import annotations

import pytest

from latent_comm_platform.crp_registers import (
    DEFAULT_REGISTER_SCHEMA,
    decode_register_value,
    encode_register_value,
    register_slots_ordered,
    validate_register_write,
)
from latent_comm_platform.crp_types import TypeTag, TypedValueError


def test_register_slot_order_stable() -> None:
    slots = register_slots_ordered()
    assert slots[0][0] == 0
    assert slots[0][1] == "INTENT"
    ids = [s[0] for s in slots]
    assert ids == sorted(ids)


def test_valid_register_write_normalizes_symbol() -> None:
    v = validate_register_write("ACTION", "hello", schema=DEFAULT_REGISTER_SCHEMA)
    assert v == "hello"


def test_invalid_register_unknown_name() -> None:
    with pytest.raises(TypedValueError):
        validate_register_write("NOT_A_REG", "x", schema=DEFAULT_REGISTER_SCHEMA)


def test_encode_decode_round_trip_int_float_enum() -> None:
    for spec in DEFAULT_REGISTER_SCHEMA.registers:
        if spec.name == "FLAGS":
            b = encode_register_value(42, spec.allowed_type)
            assert decode_register_value(b, spec.allowed_type) == 42
        if spec.name == "SCORE":
            b = encode_register_value(1.25, spec.allowed_type)
            assert decode_register_value(b, spec.allowed_type) == 1.25
        if spec.name == "STATUS":
            b = encode_register_value("running", spec.allowed_type)
            assert decode_register_value(b, spec.allowed_type) == "running"


def test_score_rejects_non_numeric_for_normalize() -> None:
    with pytest.raises(TypedValueError):
        encode_register_value("no", TypeTag.FLOAT)
