"""Behavioral tests for Ticket 5 (#6): soft-delete tombstones and update operations."""

import numpy as np
import pytest

from lsh_agent_memory import LSHMemoryIndex, TurnIndexClock


def test_delete_excludes_entries_across_lsh_cold_start_and_restarts(tmp_path):
    rng = np.random.default_rng(111)
    dim = 64
    vecs = rng.standard_normal((12, dim)).astype(np.float32)
    texts = [f"mem_{i}" for i in range(12)]

    # 1. Cold-start (unfitted) path
    with LSHMemoryIndex(dim=dim, bits=64, store_dir=tmp_path / "cold", alpha=1.0) as cold:
        cold.add(vecs[:6], texts=texts[:6])
        assert cold.active_count == 6
        removed = cold.delete([1, 4])
        assert removed == 2
        assert cold.active_count == 4

        res = cold.query(vecs[1], k=4)
        returned_ids = {r["index"] for r in res}
        assert returned_ids == {0, 2, 3, 5}

    with LSHMemoryIndex(dim=dim, bits=64, store_dir=tmp_path / "cold", alpha=1.0) as cold_reloaded:
        assert cold_reloaded.active_count == 4
        assert {r["index"] for r in cold_reloaded.query(vecs[4], k=10)} == {0, 2, 3, 5}

    # 2. Fitted (LSH) path with k == pool_n == active_count
    with LSHMemoryIndex(dim=dim, bits=64, store_dir=tmp_path / "lsh", pool_size=4, alpha=1.0) as lsh:
        lsh.fit(vecs)
        lsh.add(vecs, texts=texts)
        assert lsh.delete([0, 2, 3, 5, 7, 8, 9, 10]) == 8
        assert lsh.active_count == 4

        # Even querying directly with a deleted vector and pool_n=active_count must return all 4 active items
        res = lsh.query(vecs[0], k=4, pool_n=4)
        assert {r["index"] for r in res} == {1, 4, 6, 11}

        # Appending after deletion assigns next positional IDs without disturbing active/deleted map
        new_vec = rng.standard_normal((1, dim)).astype(np.float32)
        new_ids = lsh.add(new_vec, texts=["mem_12"])
        assert list(new_ids) == [12]
        assert lsh.active_count == 5

    with LSHMemoryIndex(dim=dim, bits=64, store_dir=tmp_path / "lsh", pool_size=5, alpha=1.0) as reloaded:
        assert reloaded.active_count == 5
        res = reloaded.query(new_vec[0], k=5, pool_n=5)
        assert res[0]["index"] == 12
        assert res[0]["text"] == "mem_12"
        assert {r["index"] for r in res} == {1, 4, 6, 11, 12}


def test_delete_edge_cases_all_idempotent_empty_and_oob(tmp_path):
    rng = np.random.default_rng(222)
    vecs = rng.standard_normal((5, 64)).astype(np.float32)

    with LSHMemoryIndex(dim=64, bits=64, store_dir=tmp_path, pool_size=5) as index:
        index.fit(vecs)
        index.add(vecs, texts=[f"m{i}" for i in range(5)])

        assert index.delete([]) == 0
        assert index.delete(2) == 1
        assert index.delete([2, 2]) == 0
        assert index.active_count == 4

        # Out-of-bounds index must raise without mutating valid indices in the same call
        with pytest.raises(IndexError):
            index.delete([1, 99])
        with pytest.raises(IndexError):
            index.delete([-1])
        assert index.active_count == 4

        # Delete remaining items
        assert index.delete([0, 1, 3, 4]) == 4
        assert index.active_count == 0
        assert index.query(vecs[0], k=5) == []


def test_update_persists_vector_bitcode_text_and_timestamp(tmp_path):
    dim = 64
    clock = TurnIndexClock(start_turn=10.0)

    v0 = np.zeros(dim, dtype=np.float32)
    v0[0] = 1.0
    v1 = np.zeros(dim, dtype=np.float32)
    v1[1] = 1.0
    v_new = np.zeros(dim, dtype=np.float32)
    v_new[2] = 5.0  # Unnormalized replacement vector

    with LSHMemoryIndex(
        dim=dim,
        bits=64,
        store_dir=tmp_path,
        clock=clock,
        pool_size=2,
        alpha=0.8,
        half_life=50.0,
    ) as index:
        # Fit with enough diverse samples covering axes 0, 1, 2
        rng = np.random.default_rng(333)
        fit_samples = np.vstack([v0, v1, v_new / 5.0, rng.standard_normal((16, dim)).astype(np.float32)])
        index.fit(fit_samples)
        index.add(np.vstack([v0, v1]), texts=["original_0", "original_1"])

        clock.step(20.0)
        index.update(0, vector=v_new, text="updated_0", timestamp=30.0)

        # New vector direction should now retrieve index 0 as top match with updated text & timestamp
        res = index.query(v_new, k=2)
        assert res[0]["index"] == 0
        assert res[0]["text"] == "updated_0"
        assert res[0]["timestamp"] == 30.0
        assert np.isclose(res[0]["score"], 1.0, atol=1e-3)

    with LSHMemoryIndex(
        dim=dim,
        bits=64,
        store_dir=tmp_path,
        clock=TurnIndexClock(start_turn=30.0),
        pool_size=2,
        alpha=0.8,
        half_life=50.0,
    ) as reloaded:
        res = reloaded.query(v_new, k=1)
        assert res[0]["index"] == 0
        assert res[0]["text"] == "updated_0"
        assert res[0]["timestamp"] == 30.0

        # Updating a deleted or out-of-bounds entry must fail
        reloaded.delete(0)
        with pytest.raises(ValueError, match="deleted"):
            reloaded.update(0, text="should_fail")
        with pytest.raises(IndexError):
            reloaded.update(99, text="oob")
