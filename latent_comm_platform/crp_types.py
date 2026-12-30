# Copyright (c) 2026 John Beimfohr. All rights reserved.
from __future__ import annotations

import struct
from enum import IntEnum
from typing import Any

# Size caps (deterministic bounds; reject oversize)
MAX_SYMBOL_LEN = 256
MAX_ENUM_LEN = 64
# Defaults for internal typed payloads (kept intentionally small).
MAX_LIST_ITEMS = 64
MAX_DICT_ENTRIES = 32
MAX_DICT_KEY_LEN = 64
MAX_BYTES = 4096
MAX_TOKEN_ID = 2**32 - 1
MAX_JSON_STR_FOR_COMPAT = 65535


class TypeTag(IntEnum):
    NULL = 0
    BOOL = 1
    INT = 2
    FLOAT = 3
    SYMBOL = 4  # short utf-8 string, symbolic
    ENUM = 5  # constrained small string
    LIST = 6
    DICT = 7
    BYTES = 8
    TOKEN = 9  # u32 id


def _pack_u8(buf: bytearray, n: int) -> None:
    buf.append(n & 0xFF)


def _pack_u16(buf: bytearray, n: int) -> None:
    buf.extend(struct.pack("!H", n & 0xFFFF))


def _pack_u32(buf: bytearray, n: int) -> None:
    buf.extend(struct.pack("!I", n & 0xFFFFFFFF))


def _pack_i64(buf: bytearray, n: int) -> None:
    buf.extend(struct.pack("!q", int(n)))


def _pack_f64(buf: bytearray, x: float) -> None:
    buf.extend(struct.pack("!d", float(x)))


def _unpack_u8(data: bytes, i: int) -> tuple[int, int]:
    return data[i], i + 1


def _unpack_u16(data: bytes, i: int) -> tuple[int, int]:
    return struct.unpack_from("!H", data, i)[0], i + 2


def _unpack_u32(data: bytes, i: int) -> tuple[int, int]:
    return struct.unpack_from("!I", data, i)[0], i + 4


def _unpack_i64(data: bytes, i: int) -> tuple[int, int]:
    return struct.unpack_from("!q", data, i)[0], i + 8


def _unpack_f64(data: bytes, i: int) -> tuple[float, int]:
    return struct.unpack_from("!d", data, i)[0], i + 8


class TypedValueError(ValueError):
    pass


# Transport limits: used for distributed binary protocol. Larger but still bounded/deterministic.
TRANSPORT_MAX_SYMBOL_LEN = 1024
TRANSPORT_MAX_ENUM_LEN = 256
TRANSPORT_MAX_LIST_ITEMS = 4096
TRANSPORT_MAX_DICT_ENTRIES = 4096
TRANSPORT_MAX_DICT_KEY_LEN = 256
TRANSPORT_MAX_BYTES = 2**20  # 1 MiB per bytes field


def _check_symbol(s: str) -> str:
    b = s.encode("utf-8")
    if len(b) > MAX_SYMBOL_LEN:
        raise TypedValueError("symbol too long")
    return s


def _check_symbol_with_limit(s: str, *, max_len: int) -> str:
    b = s.encode("utf-8")
    if len(b) > max_len:
        raise TypedValueError("symbol too long")
    return s


def normalize_for_tag(v: Any, tag: TypeTag) -> Any:
    if tag == TypeTag.NULL:
        if v is not None:
            raise TypedValueError("expected null")
        return None
    if tag == TypeTag.BOOL:
        if not isinstance(v, bool):
            raise TypedValueError("expected bool")
        return v
    if tag == TypeTag.INT:
        if not isinstance(v, int) or isinstance(v, bool):
            raise TypedValueError("expected int")
        return int(v)
    if tag == TypeTag.FLOAT:
        try:
            return float(v)
        except (TypeError, ValueError) as e:
            raise TypedValueError("expected float") from e
    if tag == TypeTag.SYMBOL:
        s = str(v)
        _check_symbol(s)
        return s
    if tag == TypeTag.ENUM:
        s = str(v)
        if len(s.encode("utf-8")) > MAX_ENUM_LEN:
            raise TypedValueError("enum too long")
        return s
    if tag == TypeTag.LIST:
        if not isinstance(v, (list, tuple)):
            raise TypedValueError("expected list")
        if len(v) > MAX_LIST_ITEMS:
            raise TypedValueError("list too long")
        return list(v)
    if tag == TypeTag.DICT:
        if not isinstance(v, dict):
            raise TypedValueError("expected dict")
        if len(v) > MAX_DICT_ENTRIES:
            raise TypedValueError("dict too large")
        for k in v:
            if len(str(k).encode("utf-8")) > MAX_DICT_KEY_LEN:
                raise TypedValueError("dict key too long")
        return dict(v)
    if tag == TypeTag.BYTES:
        if not isinstance(v, (bytes, bytearray)):
            raise TypedValueError("expected bytes")
        if len(v) > MAX_BYTES:
            raise TypedValueError("bytes too long")
        return bytes(v)
    if tag == TypeTag.TOKEN:
        n = int(v)
        if n < 0 or n > MAX_TOKEN_ID:
            raise TypedValueError("token id out of range")
        return n
    raise TypedValueError("unknown tag")


def encode_typed_value(v: Any) -> bytes:
    """Deterministic binary encoding for :class:`TypeTag` values (tag inferred)."""

    buf = bytearray()
    if v is None:
        buf.append(TypeTag.NULL)
    elif isinstance(v, bool):
        buf.append(TypeTag.BOOL)
        buf.append(1 if v else 0)
    elif isinstance(v, int) and not isinstance(v, bool):
        buf.append(TypeTag.INT)
        _pack_i64(buf, int(v))
    elif isinstance(v, float):
        buf.append(TypeTag.FLOAT)
        _pack_f64(buf, float(v))
    elif isinstance(v, (bytes, bytearray)):
        buf.append(TypeTag.BYTES)
        b = bytes(v)
        if len(b) > MAX_BYTES:
            raise TypedValueError("bytes too long")
        _pack_u32(buf, len(b))
        buf.extend(b)
    elif isinstance(v, str):
        buf.append(TypeTag.SYMBOL)
        b = _check_symbol(v).encode("utf-8")
        _pack_u16(buf, len(b))
        buf.extend(b)
    elif isinstance(v, list):
        if len(v) > MAX_LIST_ITEMS:
            raise TypedValueError("list too long")
        buf.append(TypeTag.LIST)
        _pack_u16(buf, len(v))
        for item in v:
            buf.extend(encode_typed_value(item))
    elif isinstance(v, dict):
        if len(v) > MAX_DICT_ENTRIES:
            raise TypedValueError("dict too large")
        buf.append(TypeTag.DICT)
        keys = sorted(v.keys(), key=lambda x: str(x))
        _pack_u16(buf, len(keys))
        for k in keys:
            kb = str(k).encode("utf-8")
            if len(kb) > MAX_DICT_KEY_LEN:
                raise TypedValueError("dict key too long")
            _pack_u16(buf, len(kb))
            buf.extend(kb)
            buf.extend(encode_typed_value(v[k]))
    else:
        raise TypedValueError(f"unsupported value type: {type(v)}")
    return bytes(buf)


def encode_typed_value_transport(v: Any) -> bytes:
    """
    Deterministic binary encoding for transport payloads (larger limits than `encode_typed_value`).
    Wire-compatible with `decode_typed_value_transport`.
    """

    buf = bytearray()
    if v is None:
        buf.append(TypeTag.NULL)
    elif isinstance(v, bool):
        buf.append(TypeTag.BOOL)
        buf.append(1 if v else 0)
    elif isinstance(v, int) and not isinstance(v, bool):
        buf.append(TypeTag.INT)
        _pack_i64(buf, int(v))
    elif isinstance(v, float):
        buf.append(TypeTag.FLOAT)
        _pack_f64(buf, float(v))
    elif isinstance(v, (bytes, bytearray)):
        buf.append(TypeTag.BYTES)
        b = bytes(v)
        if len(b) > TRANSPORT_MAX_BYTES:
            raise TypedValueError("bytes too long")
        _pack_u32(buf, len(b))
        buf.extend(b)
    elif isinstance(v, str):
        buf.append(TypeTag.SYMBOL)
        b = _check_symbol_with_limit(v, max_len=TRANSPORT_MAX_SYMBOL_LEN).encode("utf-8")
        _pack_u16(buf, len(b))
        buf.extend(b)
    elif isinstance(v, list):
        if len(v) > TRANSPORT_MAX_LIST_ITEMS:
            raise TypedValueError("list too long")
        buf.append(TypeTag.LIST)
        _pack_u16(buf, len(v))
        for item in v:
            buf.extend(encode_typed_value_transport(item))
    elif isinstance(v, dict):
        if len(v) > TRANSPORT_MAX_DICT_ENTRIES:
            raise TypedValueError("dict too large")
        buf.append(TypeTag.DICT)
        keys = sorted(v.keys(), key=lambda x: str(x))
        _pack_u16(buf, len(keys))
        for k in keys:
            kb = str(k).encode("utf-8")
            if len(kb) > TRANSPORT_MAX_DICT_KEY_LEN:
                raise TypedValueError("dict key too long")
            _pack_u16(buf, len(kb))
            buf.extend(kb)
            buf.extend(encode_typed_value_transport(v[k]))
    else:
        raise TypedValueError(f"unsupported value type: {type(v)}")
    return bytes(buf)


def decode_typed_value(data: bytes, i: int = 0) -> tuple[Any, int]:
    if i >= len(data):
        raise TypedValueError("truncated")
    tag, i = _unpack_u8(data, i)
    if tag == TypeTag.NULL:
        return None, i
    if tag == TypeTag.BOOL:
        b, i = _unpack_u8(data, i)
        return b != 0, i
    if tag == TypeTag.INT:
        v, i = _unpack_i64(data, i)
        return int(v), i
    if tag == TypeTag.FLOAT:
        v, i = _unpack_f64(data, i)
        return float(v), i
    if tag == TypeTag.SYMBOL or tag == TypeTag.ENUM:
        ln, i = _unpack_u16(data, i)
        s = data[i : i + ln].decode("utf-8")
        return s, i + ln
    if tag == TypeTag.BYTES:
        ln, i = _unpack_u32(data, i)
        if ln > MAX_BYTES:
            raise TypedValueError("bytes too long")
        return bytes(data[i : i + ln]), i + ln
    if tag == TypeTag.TOKEN:
        v, i = _unpack_u32(data, i)
        return int(v), i
    if tag == TypeTag.LIST:
        n, i = _unpack_u16(data, i)
        if n > MAX_LIST_ITEMS:
            raise TypedValueError("list too long")
        out: list[Any] = []
        for _ in range(n):
            item, i = decode_typed_value(data, i)
            out.append(item)
        return out, i
    if tag == TypeTag.DICT:
        n, i = _unpack_u16(data, i)
        if n > MAX_DICT_ENTRIES:
            raise TypedValueError("dict too large")
        d: dict[str, Any] = {}
        for _ in range(n):
            kln, i = _unpack_u16(data, i)
            key = data[i : i + kln].decode("utf-8")
            i += kln
            val, i = decode_typed_value(data, i)
            d[key] = val
        return d, i
    raise TypedValueError(f"unknown tag {tag}")


def decode_typed_value_transport(data: bytes, i: int = 0) -> tuple[Any, int]:
    if i >= len(data):
        raise TypedValueError("truncated")
    tag, i = _unpack_u8(data, i)
    if tag == TypeTag.NULL:
        return None, i
    if tag == TypeTag.BOOL:
        b, i = _unpack_u8(data, i)
        return b != 0, i
    if tag == TypeTag.INT:
        v, i = _unpack_i64(data, i)
        return int(v), i
    if tag == TypeTag.FLOAT:
        v, i = _unpack_f64(data, i)
        return float(v), i
    if tag == TypeTag.SYMBOL or tag == TypeTag.ENUM:
        ln, i = _unpack_u16(data, i)
        s = data[i : i + ln].decode("utf-8")
        if len(s.encode("utf-8")) > TRANSPORT_MAX_SYMBOL_LEN:
            raise TypedValueError("symbol too long")
        return s, i + ln
    if tag == TypeTag.BYTES:
        ln, i = _unpack_u32(data, i)
        if ln > TRANSPORT_MAX_BYTES:
            raise TypedValueError("bytes too long")
        return bytes(data[i : i + ln]), i + ln
    if tag == TypeTag.TOKEN:
        v, i = _unpack_u32(data, i)
        return int(v), i
    if tag == TypeTag.LIST:
        n, i = _unpack_u16(data, i)
        if n > TRANSPORT_MAX_LIST_ITEMS:
            raise TypedValueError("list too long")
        out: list[Any] = []
        for _ in range(n):
            item, i = decode_typed_value_transport(data, i)
            out.append(item)
        return out, i
    if tag == TypeTag.DICT:
        n, i = _unpack_u16(data, i)
        if n > TRANSPORT_MAX_DICT_ENTRIES:
            raise TypedValueError("dict too large")
        d: dict[str, Any] = {}
        for _ in range(n):
            kln, i = _unpack_u16(data, i)
            key = data[i : i + kln].decode("utf-8")
            i += kln
            if len(key.encode("utf-8")) > TRANSPORT_MAX_DICT_KEY_LEN:
                raise TypedValueError("dict key too long")
            val, i = decode_typed_value_transport(data, i)
            d[key] = val
        return d, i
    raise TypedValueError(f"unknown tag {tag}")


def typed_value_footprint(v: Any) -> int:
    return len(encode_typed_value(v))
