from __future__ import annotations

import difflib
import json
from dataclasses import dataclass
from pathlib import Path
from typing import Any

from rich.console import Console
from rich.table import Table


@dataclass(frozen=True)
class FileChangePreview:
    path: str
    action: str  # create|modify
    diff_unified: str


def unified_diff(path: str, before: str, after: str, *, context: int = 3) -> str:
    a = before.splitlines(True)
    b = after.splitlines(True)
    ud = difflib.unified_diff(a, b, fromfile=f"a/{path}", tofile=f"b/{path}", n=int(context))
    return "".join(ud)


def render_terminal_result(
    *,
    task_id: str,
    status: str,
    task_type: str,
    request: str,
    changes: list[FileChangePreview],
    applied: bool,
    dry_run: bool,
    effect_log_path: str | None,
    policy_log_path: str | None,
) -> None:
    c = Console()
    c.print(f"[bold]lcp[/bold] task_id={task_id} status={status} type={task_type}")
    c.print(f"request: {request}")
    c.print(f"mode: {'apply' if applied else 'dry-run' if dry_run else 'staged'}")
    if effect_log_path:
        c.print(f"effect_log: {effect_log_path}")
    if policy_log_path:
        c.print(f"policy_log: {policy_log_path}")

    tbl = Table(title="Files affected", show_lines=False)
    tbl.add_column("path")
    tbl.add_column("action")
    tbl.add_column("diff_preview")
    for ch in changes:
        preview = ch.diff_unified.strip()
        if len(preview) > 1200:
            preview = preview[:1200] + "\n... (truncated) ..."
        tbl.add_row(ch.path, ch.action, preview or "(no diff)")
    c.print(tbl)


def write_json_artifact(path: Path, payload: dict[str, Any]) -> None:
    path.parent.mkdir(parents=True, exist_ok=True)
    path.write_text(json.dumps(payload, sort_keys=True, indent=2), encoding="utf-8")

