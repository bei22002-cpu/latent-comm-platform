from __future__ import annotations

import hashlib
import os
from dataclasses import dataclass
from pathlib import Path
from typing import Any, Literal


TaskType = Literal["endpoint", "refactor", "tests"]


@dataclass(frozen=True)
class PlannedChange:
    path: str
    action: Literal["create", "modify"]
    before_text: str
    after_text: str

    def to_dict(self) -> dict[str, Any]:
        return {
            "path": self.path,
            "action": self.action,
            "before_sha256": hashlib.sha256(self.before_text.encode("utf-8")).hexdigest(),
            "after_sha256": hashlib.sha256(self.after_text.encode("utf-8")).hexdigest(),
        }


@dataclass(frozen=True)
class ProductTaskSpec:
    task_type: TaskType
    request: str
    file_path: str | None
    constraints: dict[str, Any]


def infer_task_type(request: str, *, file_path: str | None) -> TaskType:
    r = (request or "").lower()
    if "test" in r:
        return "tests"
    if file_path or any(k in r for k in ("refactor", "async", "cleanup", "simplify")):
        return "refactor"
    return "endpoint"


def build_task_spec(request: str, *, file_path: str | None) -> ProductTaskSpec:
    tt = infer_task_type(request, file_path=file_path)
    constraints: dict[str, Any] = {"allowed_task_types": ["endpoint", "refactor", "tests"]}
    if file_path:
        constraints["file_boundary"] = str(file_path)
    return ProductTaskSpec(task_type=tt, request=str(request), file_path=file_path, constraints=constraints)


def _endpoint_insert(existing: str) -> str:
    # Minimal deterministic insertion: append if not already present.
    marker = "def health("
    if marker in existing:
        return existing
    snippet = (
        "\n\nfrom fastapi import APIRouter\n\nrouter = APIRouter()\n\n"
        "@router.get(\"/health\")\n"
        "def health() -> dict[str, str]:\n"
        "    return {\"status\": \"ok\"}\n"
    )
    return (existing.rstrip() + snippet + "\n") if existing.strip() else (snippet + "\n")


def _refactor_make_async(existing: str) -> str:
    # Deterministic, minimal: convert first top-level "def " into "async def ".
    lines = existing.splitlines(True)
    for i, ln in enumerate(lines):
        if ln.startswith("def "):
            lines[i] = "async " + ln
            break
    return "".join(lines)


def _tests_for_module(path: Path, module_text: str) -> tuple[str, str]:
    name = path.stem
    test_name = f"test_{name}.py"
    # Prefer repo-root ./tests for pytest discovery.
    # If the module is under latent_comm_platform/, import via package-qualified path.
    repo_root = Path(os.getcwd())
    tests_dir = repo_root / "tests"
    out_dir = tests_dir if tests_dir.is_dir() else repo_root
    out_path = str(out_dir / test_name)
    mod_import = f"latent_comm_platform.{name}" if "latent_comm_platform" in str(path.parent) else name
    body = (
        f"import {mod_import} as mod\n\n\n"
        f"def test_{name}_imports() -> None:\n"
        f"    assert mod is not None\n"
    )
    return out_path, body


def plan_changes(
    spec: ProductTaskSpec,
    *,
    file_text: str | None,
    workspace_root: str | None = None,
) -> list[PlannedChange]:
    root = Path(workspace_root or os.getcwd())
    changes: list[PlannedChange] = []

    if spec.task_type == "endpoint":
        if spec.file_path:
            before = file_text or ""
            after = _endpoint_insert(before)
            action: Literal["create", "modify"] = "modify"
            changes.append(PlannedChange(path=str(spec.file_path), action=action, before_text=before, after_text=after))
        else:
            # Propose new file under app/api/health.py
            out = root / "app" / "api" / "health.py"
            after = _endpoint_insert("")
            changes.append(PlannedChange(path=str(out), action="create", before_text="", after_text=after))
        return changes

    if spec.task_type == "refactor":
        if not spec.file_path:
            return []
        before = file_text or ""
        after = _refactor_make_async(before)
        if after != before:
            changes.append(PlannedChange(path=str(spec.file_path), action="modify", before_text=before, after_text=after))
        return changes

    if spec.task_type == "tests":
        if not spec.file_path:
            return []
        p = Path(str(spec.file_path))
        out_path, after = _tests_for_module(p, file_text or "")
        changes.append(PlannedChange(path=str(out_path), action="create", before_text="", after_text=after))
        return changes

    return changes

