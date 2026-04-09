from __future__ import annotations

import asyncio
import hashlib
import json
from pathlib import Path
from typing import Any

import typer
from rich import print as rprint

from ..config import get_settings
from ..orchestrator import Orchestrator
from ..validation.determinism_check import wait_task_graph_complete, wait_until_queue_quiet
from .adapter import build_task_spec, plan_changes
from .file_effects import read_file_via_effect, write_file_via_effect
from .output import FileChangePreview, render_terminal_result, unified_diff, write_json_artifact


app = typer.Typer(no_args_is_help=True, add_completion=False)

@app.callback()
def _root() -> None:
    """Deterministic code-task automation CLI."""


def _sha256_hex(s: str) -> str:
    return hashlib.sha256(s.encode("utf-8")).hexdigest()


def _read_file_bounded(path: Path, *, max_bytes: int = 200_000) -> tuple[str, str]:
    b = path.read_bytes()
    if len(b) > max_bytes:
        b = b[:max_bytes]
    try:
        txt = b.decode("utf-8", errors="replace")
    except Exception:
        txt = b.decode("latin-1", errors="replace")
    return txt, hashlib.sha256(b).hexdigest()


def _compose_goal(user_goal: str, *, file_path: str | None, file_text: str | None, file_fp: str | None) -> str:
    # Product wedge instruction framing. Keep deterministic and bounded.
    goal = user_goal.strip()
    if not file_path:
        return f"PRODUCT_TASK:dev_automation\nREQUEST:{goal}"
    return (
        "PRODUCT_TASK:dev_automation\n"
        f"REQUEST:{goal}\n"
        f"FILE_PATH:{file_path}\n"
        f"FILE_FINGERPRINT_SHA256:{file_fp or ''}\n"
        "FILE_TEXT_BEGIN\n"
        f"{file_text or ''}\n"
        "FILE_TEXT_END"
    )


@app.command("run")
def run_cmd(
    request: str = typer.Argument(..., help="Developer automation request (endpoint/refactor/tests)"),
    file: Path | None = typer.Option(None, "--file", exists=True, dir_okay=False, help="Optional file context"),
    mode: str = typer.Option("latent", "--mode", help="Runtime mode (default: latent)"),
    task_id: str = typer.Option("", "--task-id", help="Optional deterministic task id override"),
    out_json: Path | None = typer.Option(None, "--out-json", help="Write JSON result artifact"),
    dry_run: bool = typer.Option(True, "--dry-run/--no-dry-run", help="Do not write files (default: on)"),
    apply: bool = typer.Option(False, "--apply", help="Apply file writes (overrides --dry-run)"),
) -> None:
    """
    Deterministic developer code-task automation:
    - Generate backend endpoint
    - Refactor code safely
    - Add tests for existing code
    """

    async def _run() -> dict[str, Any]:
        settings = get_settings()
        ftxt: str | None = None
        ffp: str | None = None
        fpath_s: str | None = str(file) if file is not None else None
        if file is not None:
            # Route read through effect system when enabled.
            ftxt, _read_res = read_file_via_effect(task_id=task_id.strip() or "tmp", path=file, settings=settings)
            # Bounded fingerprint for determinism.
            _, ffp = _read_file_bounded(file)

        composed = _compose_goal(str(request), file_path=fpath_s, file_text=ftxt, file_fp=ffp)
        tid = task_id.strip() or ("lcp-" + _sha256_hex(composed)[:12])

        # Product adapter: plan file changes deterministically.
        spec = build_task_spec(str(request), file_path=fpath_s)
        planned = plan_changes(spec, file_text=ftxt, workspace_root=str(Path.cwd()))
        previews: list[FileChangePreview] = []
        write_results: list[dict[str, Any]] = []
        do_apply = bool(apply)
        do_dry = (not do_apply) and bool(dry_run)

        # For endpoint without file, still run through orchestrator for baseline behavior + audit.
        orch_state: dict[str, Any] | None = None
        orch_metrics: dict[str, Any] | None = None
        orch_cost: dict[str, Any] | None = None
        audit_tail: list[dict[str, Any]] = []
        if spec.task_type == "endpoint" and fpath_s is None:
            orch = Orchestrator(settings=settings)
            orch.publish_audit = []
            await orch.init()
            await orch.start()
            await orch.submit_task(task_id=tid, goal=composed, mode=str(mode))
            await wait_task_graph_complete(orch, tid, timeout=15.0)
            await wait_until_queue_quiet(orch, timeout=3.0)
            orch_state = orch.get_task_state(tid)
            audit = [m.model_dump() for m in (orch.publish_audit or [])]
            audit_tail = audit[-5:]
            orch_metrics = orch.metrics.snapshot()
            orch_cost = orch.cost.snapshot()
            await orch.shutdown()

        for ch in planned:
            previews.append(FileChangePreview(path=ch.path, action=ch.action, diff_unified=unified_diff(ch.path, ch.before_text, ch.after_text)))
            if do_apply:
                res = write_file_via_effect(task_id=tid, path=Path(ch.path), before=ch.before_text, after=ch.after_text, settings=settings, apply=True)
            else:
                res = write_file_via_effect(task_id=tid, path=Path(ch.path), before=ch.before_text, after=ch.after_text, settings=settings, apply=False)
            write_results.append(res.__dict__)

        status = "ok" if all(r.get("ok") for r in write_results) else "failed"
        payload = {
            "task_id": tid,
            "task_type": spec.task_type,
            "request": spec.request,
            "dry_run": bool(do_dry),
            "applied": bool(do_apply),
            "planned_files": [c.to_dict() for c in planned],
            "write_results": write_results,
            "orchestrator_state": orch_state,
            "metrics": orch_metrics,
            "cost": orch_cost,
            "audit_tail": audit_tail,
            "status": status,
        }
        render_terminal_result(
            task_id=tid,
            status=status,
            task_type=spec.task_type,
            request=spec.request,
            changes=previews,
            applied=do_apply,
            dry_run=do_dry,
            effect_log_path=str(getattr(settings, "effect_log_path", "") or "") or None,
            policy_log_path=str(getattr(settings, "policy_log_path", "") or "") or None,
        )
        return payload

    res = asyncio.run(_run())
    if out_json is not None:
        write_json_artifact(out_json, res)


@app.command("version")
def version_cmd() -> None:
    rprint({"version": "0.1.0"})


def main() -> None:
    app()


if __name__ == "__main__":
    main()

