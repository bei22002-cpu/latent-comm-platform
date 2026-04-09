from __future__ import annotations

import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from .. import __version__


@dataclass(frozen=True)
class ValidationSnapshot:
    runtime_version: str
    schema_versions: dict[str, Any]
    benchmark_results: dict[str, Any]
    determinism_results: dict[str, Any]
    fault_injection_summary: dict[str, Any]
    regression_gates: dict[str, Any]

    def to_dict(self) -> dict[str, Any]:
        return {
            "runtime_version": self.runtime_version,
            "schema_versions": dict(self.schema_versions),
            "benchmark_results": dict(self.benchmark_results),
            "determinism_results": dict(self.determinism_results),
            "fault_injection_summary": dict(self.fault_injection_summary),
            "regression_gates": dict(self.regression_gates),
        }


def write_snapshot(path: str | Path, snap: ValidationSnapshot) -> None:
    p = Path(path)
    p.parent.mkdir(parents=True, exist_ok=True)
    blob = json.dumps(snap.to_dict(), sort_keys=True, indent=2)
    p.write_text(blob, encoding="utf-8")


def default_snapshot(
    *,
    schema_versions: dict[str, Any] | None = None,
    benchmark_results: dict[str, Any] | None = None,
    determinism_results: dict[str, Any] | None = None,
    fault_injection_summary: dict[str, Any] | None = None,
    regression_gates: dict[str, Any] | None = None,
) -> ValidationSnapshot:
    return ValidationSnapshot(
        runtime_version=str(__version__),
        schema_versions=dict(schema_versions or {}),
        benchmark_results=dict(benchmark_results or {}),
        determinism_results=dict(determinism_results or {}),
        fault_injection_summary=dict(fault_injection_summary or {}),
        regression_gates=dict(regression_gates or {}),
    )

