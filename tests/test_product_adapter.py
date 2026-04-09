from __future__ import annotations

from latent_comm_platform.product.adapter import build_task_spec, infer_task_type, plan_changes


def test_adapter_classification_endpoint() -> None:
    assert infer_task_type("add a fastapi health endpoint", file_path=None) == "endpoint"


def test_adapter_classification_tests() -> None:
    assert infer_task_type("generate tests for this module", file_path="x.py") == "tests"


def test_adapter_classification_refactor() -> None:
    assert infer_task_type("refactor this function to be async", file_path="x.py") == "refactor"


def test_dry_run_plans_changes_deterministically() -> None:
    spec = build_task_spec("refactor this function to be async", file_path="m.py")
    before = "def f():\n    return 1\n"
    changes = plan_changes(spec, file_text=before, workspace_root=".")
    assert len(changes) == 1
    assert changes[0].after_text.startswith("async def")

