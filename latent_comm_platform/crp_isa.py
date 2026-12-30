# Copyright (c) 2026 John Beimfohr. All rights reserved.
from __future__ import annotations

import re
from copy import deepcopy
from typing import Any, Callable

from .protocol import CRPAtom, CRPOp

# Formal ISA: opcode → argument schema (names, types, optional enum per key).

ArgSpec = dict[str, Any]

OPCODE_SPECS: dict[str, ArgSpec] = {
    "INTENT": {
        "required": [["v", "type"]],
        "keys": {"v": {"type": "enum", "values": {"PLAN", "EXECUTE", "CRITIQUE", "QUERY"}}},
    },
    "ACTION": {"required": [["v", "verb"]], "keys": {"v": {"type": "symbol_str", "max": 48}}},
    "TARGET": {"required": [["v", "object"]], "keys": {"v": {"type": "symbol_str", "max": 64}}},
    "ENTITY": {"keys": {"v": {"type": "symbol_str", "max": 80}}},
    "CONSTRAINT": {
        "keys": {
            "kind": {"type": "enum", "values": {"NUM", "RANGE", "FLAG"}},
            "v": {"type": "symbol_str", "max": 32},
        }
    },
    "GOAL": {
        "keys": {
            "fp": {"type": "hex_str", "max": 32},
            "g": {"type": "phrase", "max_chars": 256, "max_words": 12},
        }
    },
    "SUBGOAL": {"keys": {"id": {"type": "symbol_str", "max": 32}}},
    "STEP": {
        "keys": {
            "id": {"type": "symbol_str", "max": 24},
            "do": {"type": "symbol_str", "max": 24},
            "obj": {"type": "symbol_str", "max": 32},
            "meta": {"type": "symbol_str", "max": 24},
            "h": {"type": "hex_str", "max": 24},
            "n": {"type": "json_scalar"},
        }
    },
    "CHECK": {"keys": {"q": {"type": "symbol_str", "max": 40}}},
    "CHECK": {"keys": {"q": {"type": "symbol_str", "max": 40}}},
    "FAIL": {"keys": {"q": {"type": "symbol_str", "max": 40}, "k": {"type": "symbol_str", "max": 80}}},
    "OK": {
        "keys": {
            "q": {"type": "symbol_str", "max": 40},
            "plan_fp": {"type": "hex_str", "max": 66},
            "branch": {"type": "symbol_str", "max": 24},
            "join": {"type": "symbol_str", "max": 24},
            "branches": {"type": "symbol_str", "max": 80},
            "h": {"type": "symbol_str", "max": 48},
        }
    },
    "TOOL": {"keys": {"t": {"type": "symbol_str", "max": 24}, "k": {"type": "symbol_str", "max": 40}}},
    "PATCH": {"keys": {"path": {"type": "symbol_str", "max": 120}}},
    "RUN": {"keys": {"cmd": {"type": "symbol_str", "max": 64}}},
    "MEM_PUT": {"keys": {"slot": {"type": "symbol_str", "max": 40}}},
    "MEM_GET": {"keys": {"slot": {"type": "symbol_str", "max": 40}}},
    "MEM_PRUNE": {"keys": {"level": {"type": "enum", "values": {"SOFT", "HARD"}}}},
}


class CRPIsaViolation(Exception):
    """Invalid CRP atom per instruction set."""


_SYMBOL_RE = re.compile(r"^[A-Za-z0-9_./:\-]+$")
_HEXish_RE = re.compile(r"^[a-fA-F0-9:_\-]{0,66}$")


def _check_symbol_str(val: str, max_len: int, strict_symbolic: bool) -> None:
    if len(val) > max_len:
        raise CRPIsaViolation(f"string too long (max {max_len})")
    if strict_symbolic and val and not _SYMBOL_RE.match(val):
        raise CRPIsaViolation(f"non-symbolic string: {val[:40]!r}")


def _check_hexish(val: str, max_len: int) -> None:
    if len(val) > max_len:
        raise CRPIsaViolation("hex/fingerprint field too long")
    if val and not _HEXish_RE.match(val):
        raise CRPIsaViolation(f"invalid fingerprint token: {val[:20]!r}")


def normalize_atom(atom: CRPAtom) -> CRPAtom:
    """Uppercase enum-like fields, trim strings, round weight."""

    spec = OPCODE_SPECS.get(atom.op.value, {})
    args = deepcopy(atom.args)
    keys_meta = spec.get("keys", {})
    for k, v in list(args.items()):
        if isinstance(v, str):
            args[k] = v.strip()
        if k in keys_meta:
            meta = keys_meta[k]
            if meta.get("type") == "enum" and isinstance(args.get(k), str):
                args[k] = args[k].upper()
    w = round(float(atom.w), 6)
    return CRPAtom(op=atom.op, args=args, w=w)


def validate_atom(atom: CRPAtom, *, strict_symbolic_mode: bool = False) -> None:
    name = atom.op.value
    spec = OPCODE_SPECS.get(name)
    if spec is None:
        raise CRPIsaViolation(f"unknown opcode in ISA: {name}")

    args = atom.args
    for req in spec.get("required", []):
        if isinstance(req, list):
            alternatives = req
            if not any(a in args and args[a] is not None and str(args[a]) != "" for a in alternatives):
                raise CRPIsaViolation(f"{name} requires one of {alternatives}")
        else:
            if req not in args:
                raise CRPIsaViolation(f"{name} missing required key {req}")

    for key, meta in spec.get("keys", {}).items():
        if key not in args:
            continue
        val = args[key]
        t = meta.get("type")
        if t == "phrase":
            s = str(val).strip()
            if len(s) > int(meta.get("max_chars", 256)):
                raise CRPIsaViolation(f"{name}.{key}: phrase too long")
            words = s.split()
            if len(words) > int(meta.get("max_words", 12)):
                raise CRPIsaViolation(f"{name}.{key}: too many words (symbolic phrases only)")
            if strict_symbolic_mode and any(len(w) > 48 for w in words):
                raise CRPIsaViolation(f"{name}.{key}: word too long")
        elif t == "enum":
            allowed = meta["values"]
            s = str(val).upper()
            if s not in allowed:
                raise CRPIsaViolation(f"{name}.{key} must be one of {allowed}, got {val!r}")
        elif t == "symbol_str":
            _check_symbol_str(str(val), int(meta.get("max", 64)), strict_symbolic_mode)
        elif t == "hex_str":
            _check_hexish(str(val), int(meta.get("max", 66)))
        elif t == "json_scalar":
            if isinstance(val, str):
                _check_symbol_str(val, 32, strict_symbolic_mode)
            elif not isinstance(val, (int, float, bool)):
                raise CRPIsaViolation(f"{name}.{key}: invalid scalar")

    if strict_symbolic_mode:
        for key, val in args.items():
            if isinstance(val, str) and key not in spec.get("keys", {}):
                _check_symbol_str(val, 96, True)


def validate_packet_atoms(
    atoms: list[CRPAtom],
    *,
    strict_symbolic_mode: bool = False,
    normalize: bool = True,
) -> list[CRPAtom]:
    """Validate each atom; optionally normalize. Raises CRPIsaViolation on first error."""

    out: list[CRPAtom] = []
    for a in atoms:
        a2 = normalize_atom(a) if normalize else a
        validate_atom(a2, strict_symbolic_mode=strict_symbolic_mode)
        out.append(a2)
    return out


def register_opcode_extension(name: str, spec: ArgSpec) -> None:
    """Allow runtime extension of the ISA (e.g. domain opcodes)."""

    OPCODE_SPECS[name] = spec
