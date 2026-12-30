# Copyright (c) 2026 John Beimfohr. All rights reserved.
from __future__ import annotations

from dataclasses import dataclass
from typing import Any

from .crp_types import TypeTag, TypedValueError, decode_typed_value, encode_typed_value, normalize_for_tag
from .schema_versions import REGISTER_SCHEMA_VERSION


@dataclass(frozen=True)
class RegisterSpec:
    """One fixed VM register slot."""

    name: str
    slot_id: int
    allowed_type: TypeTag
    default_python: Any  # materialized default (str / None / 0 / etc.)

    def default_encoded(self) -> bytes:
        return encode_register_value(self.default_python, self.allowed_type)


# Stable slot table (sorted by slot_id). Do not reorder without bumping REGISTER_SCHEMA_VERSION.
_BUILTIN_REGISTERS: tuple[RegisterSpec, ...] = (
    RegisterSpec("INTENT", 0, TypeTag.SYMBOL, ""),
    RegisterSpec("ACTION", 1, TypeTag.SYMBOL, ""),
    RegisterSpec("TARGET", 2, TypeTag.SYMBOL, ""),
    RegisterSpec("ENTITY", 3, TypeTag.SYMBOL, ""),
    RegisterSpec("CONSTRAINT", 4, TypeTag.SYMBOL, ""),
    RegisterSpec("STATUS", 5, TypeTag.ENUM, "idle"),
    RegisterSpec("SCORE", 6, TypeTag.FLOAT, 0.0),
    RegisterSpec("FLAGS", 7, TypeTag.INT, 0),
) + tuple(
    RegisterSpec(f"TMP{i}", 8 + i, TypeTag.SYMBOL, "")
    for i in range(8)  # TMP0 .. TMP7 → slots 8..15
)

_SLOT_BY_NAME: dict[str, RegisterSpec] = {s.name: s for s in _BUILTIN_REGISTERS}
assert len(_SLOT_BY_NAME) == len(_BUILTIN_REGISTERS)


@dataclass(frozen=True)
class RegisterFileSchema:
    """Fixed register file layout for one schema version."""

    version: str
    registers: tuple[RegisterSpec, ...] = _BUILTIN_REGISTERS

    @property
    def slot_count(self) -> int:
        return len(self.registers)

    def spec_for_name(self, name: str) -> RegisterSpec | None:
        return _SLOT_BY_NAME.get(name)

    def spec_for_slot(self, slot_id: int) -> RegisterSpec | None:
        if 0 <= slot_id < len(self.registers):
            return self.registers[slot_id]
        return None


DEFAULT_REGISTER_SCHEMA = RegisterFileSchema(version=REGISTER_SCHEMA_VERSION)


def encode_register_value(value: Any, allowed: TypeTag) -> bytes:
    v = normalize_for_tag(value, allowed)
    if allowed == TypeTag.ENUM and isinstance(v, str):
        from .crp_types import MAX_ENUM_LEN, _pack_u16

        buf = bytearray()
        buf.append(TypeTag.ENUM)
        b = v.encode("utf-8")
        if len(b) > MAX_ENUM_LEN:
            raise TypedValueError("enum too long")
        _pack_u16(buf, len(b))
        buf.extend(b)
        return bytes(buf)
    return encode_typed_value(v)


def decode_register_value(data: bytes, allowed: TypeTag) -> Any:
    v, rest = decode_typed_value(data, 0)
    if rest != len(data):
        raise TypedValueError("trailing garbage in register blob")
    normalize_for_tag(v, allowed)
    return v


def validate_register_write(name: str, value: Any, *, schema: RegisterFileSchema | None = None) -> Any:
    sch = schema or DEFAULT_REGISTER_SCHEMA
    spec = sch.spec_for_name(name)
    if spec is None:
        raise TypedValueError(f"unknown register {name!r}")
    return normalize_for_tag(value, spec.allowed_type)


def register_slots_ordered() -> list[tuple[int, str, TypeTag]]:
    return [(s.slot_id, s.name, s.allowed_type) for s in _BUILTIN_REGISTERS]


def snapshot_registers_array(slots: list[Any]) -> dict[str, Any]:
    """Compact trace snapshot: slot index → {name, value}."""

    out: dict[str, Any] = {}
    for spec in _BUILTIN_REGISTERS:
        if spec.slot_id < len(slots):
            v = slots[spec.slot_id]
            if v is not None and v != "" and v != spec.default_python:
                out[str(spec.slot_id)] = {"n": spec.name, "t": int(spec.allowed_type), "v": v}
    return out


# Phase 13: fast-path slot indices for core registers (stable by schema).
SLOT_INTENT = _SLOT_BY_NAME["INTENT"].slot_id
SLOT_ACTION = _SLOT_BY_NAME["ACTION"].slot_id
SLOT_TARGET = _SLOT_BY_NAME["TARGET"].slot_id
SLOT_STATUS = _SLOT_BY_NAME["STATUS"].slot_id
SLOT_SCORE = _SLOT_BY_NAME["SCORE"].slot_id
SLOT_FLAGS = _SLOT_BY_NAME["FLAGS"].slot_id


def fast_set_core_symbol(slots: list[Any], slot_id: int, value: str) -> None:
    # Caller must ensure typed/validated; used only for hot loop after bytecode validation.
    if slot_id < 0:
        return
    while len(slots) <= slot_id:
        slots.append(None)
    slots[slot_id] = value
