from __future__ import annotations

import json
from pathlib import Path

from typer.testing import CliRunner

from latent_comm_platform.product.cli import app


def test_cli_dry_run_writes_json_artifact(tmp_path: Path) -> None:
    runner = CliRunner()
    out = tmp_path / "out.json"
    r = runner.invoke(app, ["run", "add a fastapi health endpoint", "--out-json", str(out)])
    assert r.exit_code == 0
    data = json.loads(out.read_text(encoding="utf-8"))
    assert data["task_id"].startswith("lcp-")
    assert data["dry_run"] is True

