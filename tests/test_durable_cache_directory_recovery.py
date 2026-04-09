from __future__ import annotations

from latent_comm_platform.distributed.cache_directory import CacheDirectory


def test_cache_directory_persistence_includes_durable_fields() -> None:
    cd = CacheDirectory()
    cd.merge_cache_summary("w0", version=1, bytecode_hashes=["h1"], prefix_keys=["p1"], jit_hot_hashes=["h1"], now_mono=1.0)
    obj = cd.to_json_obj()
    assert "update_seq" in obj
    assert "last_merge_source" in obj
    cd2 = CacheDirectory.from_json_obj(obj)
    assert cd2.update_seq >= 1
    assert cd2.last_merge_source.get("w0", {}).get("version") == 1

