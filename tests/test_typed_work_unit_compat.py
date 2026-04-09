from __future__ import annotations

from dataclasses import replace

import pytest

from latent_comm_platform.config import Settings
from latent_comm_platform.crp_bytecode import bytecode_sha256, compile_atoms_to_bytecode
from latent_comm_platform.distributed.work_unit import (
    CURRENT_WORK_UNIT_BUNDLE,
    WorkUnit,
    WorkUnitSchemaError,
    check_work_unit_compatibility,
    host_contract_from_settings,
)
from latent_comm_platform.protocol import CRPAtom, CRPOp


def _sample_unit(**schema_kw: str) -> WorkUnit:
    bc = compile_atoms_to_bytecode([CRPAtom(op=CRPOp.OK, args={})])
    h = bytecode_sha256(bc)
    return WorkUnit(
        task_id="t",
        node_id="n",
        bytecode_sha256=h,
        bytecode=bc,
        schema_version="1",
        context_signature=None,
        execution_mode="vm",
        sandbox={"max_instructions": 32, "timeout_sec": 5.0, "max_memory_estimate": 1000},
        retry_count=0,
        parent={},
        **schema_kw,
    )


def test_legacy_unit_accepted_by_legacy_host() -> None:
    wu = _sample_unit()
    host = dict.fromkeys(CURRENT_WORK_UNIT_BUNDLE, "0")
    check_work_unit_compatibility(host, wu)


def test_typed_unit_rejected_by_legacy_host() -> None:
    wu = _sample_unit(
        register_schema_version=CURRENT_WORK_UNIT_BUNDLE["register_schema_version"],
        state_schema_version=CURRENT_WORK_UNIT_BUNDLE["state_schema_version"],
        bytecode_schema_version=CURRENT_WORK_UNIT_BUNDLE["bytecode_schema_version"],
        work_unit_schema_version=CURRENT_WORK_UNIT_BUNDLE["work_unit_schema_version"],
    )
    host = dict.fromkeys(CURRENT_WORK_UNIT_BUNDLE, "0")
    with pytest.raises(WorkUnitSchemaError) as ei:
        check_work_unit_compatibility(host, wu)
    assert ei.value.code == "SCHEMA_INCOMPATIBLE"


def test_typed_host_accepts_typed_unit() -> None:
    wu = _sample_unit(
        register_schema_version=CURRENT_WORK_UNIT_BUNDLE["register_schema_version"],
        state_schema_version=CURRENT_WORK_UNIT_BUNDLE["state_schema_version"],
        bytecode_schema_version=CURRENT_WORK_UNIT_BUNDLE["bytecode_schema_version"],
        work_unit_schema_version=CURRENT_WORK_UNIT_BUNDLE["work_unit_schema_version"],
    )
    host = dict(CURRENT_WORK_UNIT_BUNDLE)
    check_work_unit_compatibility(host, wu)


def test_host_contract_from_settings() -> None:
    legacy = host_contract_from_settings(replace(Settings(), work_unit_typed_contract_host=False))
    assert legacy["register_schema_version"] == "0"
    typed = host_contract_from_settings(replace(Settings(), work_unit_typed_contract_host=True))
    assert typed["register_schema_version"] == CURRENT_WORK_UNIT_BUNDLE["register_schema_version"]
