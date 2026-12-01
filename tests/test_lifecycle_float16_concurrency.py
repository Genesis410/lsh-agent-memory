"""Behavioral tests for Ticket 4 (#5): deterministic lifecycle, float16 default, and thread safety."""

from concurrent.futures import ThreadPoolExecutor
import shutil
import numpy as np
import pytest

from lsh_agent_memory import BitwiseCountBackend, LSHMemoryIndex


def test_context_manager_and_close_release_handles_cleanly(tmp_path):
    store_dir = tmp_path / "managed_store"
    rng = np.random.default_rng(707)
    vecs = rng.standard_normal((30, 128)).astype(np.float32)
    texts = [f"doc_{i}" for i in range(30)]

    backend = BitwiseCountBackend(workers=2, min_parallel_size=10)
    with LSHMemoryIndex(
        dim=128,
        bits=128,
        store_dir=store_dir,
        pool_size=15,
        hamming_backend=backend,
    ) as index:
        index.fit(vecs)
        index.add(vecs, texts=texts)
        res = index.query(vecs[5], k=1)
        assert res[0]["index"] == 5

    # Idempotent close & closed-guard assertions
    index.close()
    with pytest.raises(RuntimeError, match="closed"):
        index.query(vecs[0], k=1)
    with pytest.raises(RuntimeError, match="closed"):
        index.add(vecs[:1])

    # Re-opening verifies state was flushed on exit, then closing allows strict directory deletion
    reopened = LSHMemoryIndex(dim=128, bits=128, store_dir=store_dir, pool_size=15)
    assert reopened.store.count == 30
    assert reopened.query(vecs[5], k=1)[0]["text"] == "doc_5"
    reopened.close()

    # Must succeed without ignore_errors=True even on Windows
    shutil.rmtree(store_dir)
    assert not store_dir.exists()


def test_default_raw_dtype_is_float16_and_float32_is_configurable(tmp_path):
    rng = np.random.default_rng(808)
    vecs = rng.standard_normal((40, 128)).astype(np.float32)
    texts = [f"m_{i}" for i in range(40)]

    with LSHMemoryIndex(dim=128, bits=128, store_dir=tmp_path / "f16", pool_size=20) as idx_f16:
        assert idx_f16.raw_dtype == np.dtype(np.float16)
        idx_f16.fit(vecs)
        idx_f16.add(vecs, texts=texts)
        res_f16 = idx_f16.query(vecs[17], k=3)
        assert res_f16[0]["index"] == 17
        assert res_f16[0]["text"] == "m_17"

    with LSHMemoryIndex(
        dim=128,
        bits=128,
        store_dir=tmp_path / "f32",
        raw_dtype=np.float32,
        pool_size=20,
    ) as idx_f32:
        assert idx_f32.raw_dtype == np.dtype(np.float32)
        idx_f32.fit(vecs)
        idx_f32.add(vecs, texts=texts)
        res_f32 = idx_f32.query(vecs[17], k=3)
        assert res_f32[0]["index"] == 17


def test_concurrent_add_and_query_thread_safety(tmp_path):
    rng = np.random.default_rng(909)
    dim = 64
    base_vecs = rng.standard_normal((20, dim)).astype(np.float32)

    with LSHMemoryIndex(
        dim=dim,
        bits=64,
        store_dir=tmp_path / "concurrent",
        pool_size=20,
        hamming_backend=BitwiseCountBackend(workers=2, min_parallel_size=30),
    ) as index:
        index.fit(base_vecs)
        index.add(base_vecs, texts=[f"base_{i}" for i in range(20)])

        def writer_task(worker_id: int) -> int:
            local_rng = np.random.default_rng(1000 + worker_id)
            added = 0
            for step in range(5):
                batch = local_rng.standard_normal((4, dim)).astype(np.float32)
                batch_texts = [f"w{worker_id}_s{step}_i{j}" for j in range(4)]
                index.add(batch, texts=batch_texts)
                added += 4
            return added

        def reader_task(worker_id: int) -> int:
            local_rng = np.random.default_rng(2000 + worker_id)
            queries_ok = 0
            for _ in range(15):
                q = local_rng.standard_normal(dim).astype(np.float32)
                res = index.query(q, k=5)
                assert len(res) <= 5
                queries_ok += 1
            return queries_ok

        with ThreadPoolExecutor(max_workers=8) as pool:
            w_futs = [pool.submit(writer_task, wid) for wid in range(4)]
            r_futs = [pool.submit(reader_task, rid) for rid in range(4)]
            total_added = sum(f.result() for f in w_futs)
            total_queries = sum(f.result() for f in r_futs)

        assert total_added == 80
        assert total_queries == 60
        assert index.store.count == 100
        assert index.codes is not None
        assert len(index.codes) == 100
        assert index.query(base_vecs[3], k=1)[0]["text"] == "base_3"
