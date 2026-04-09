from __future__ import annotations

from latent_comm_platform.distributed.cache_directory import CacheDirectory


def test_jit_metadata_persists_advisory_and_restores() -> None:
    cd = CacheDirectory()
    cd.merge_cache_summary(
        "w0",
        version=1,
        bytecode_hashes=[],
        prefix_keys=[],
        jit_hot_hashes=["h1"],
        jit_verified_hashes=["h1"],
        jit_plan_fps={"h1": "fp1"},
        now_mono=1.0,
    )
    obj = cd.to_json_obj()
    cd2 = CacheDirectory.from_json_obj(obj)
    assert "h1" in cd2.worker_jit_verified.get("w0", frozenset())
    assert cd2.worker_jit_plan_fp.get("w0", {}).get("h1") == "fp1"

