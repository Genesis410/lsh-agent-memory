"""Behavioral tests for Ticket 1 (#2): bitcode persistence, config validation, and L2 normalization."""

import numpy as np
import pytest

from lsh_agent_memory import BitwiseCountBackend, LSHMemoryIndex, MemmapStore, TurnIndexClock


class SpyHammingBackend:
    """Wrapper backend to verify queries execute via LSH Hamming search rather than brute-force."""

    def __init__(self) -> None:
        self._inner = BitwiseCountBackend(workers=1, min_parallel_size=10_000)
        self.calls = 0

    def search(self, q_code: np.ndarray, codes: np.ndarray, n: int):
        self.calls += 1
        return self._inner.search(q_code, codes, n)


def test_fit_then_add_persists_bitcodes_and_uses_lsh_on_reload(tmp_path):
    rng = np.random.default_rng(7)
    dim = 64
    fit_vecs = rng.standard_normal((20, dim)).astype(np.float32)
    add_vecs = rng.standard_normal((25, dim)).astype(np.float32)
    texts = [f"memory_{i}" for i in range(25)]

    index = LSHMemoryIndex(dim=dim, bits=64, store_dir=tmp_path, pool_size=15)
    index.fit(fit_vecs)
    index.add(add_vecs, texts=texts)

    spy = SpyHammingBackend()
    reloaded = LSHMemoryIndex(
        dim=dim,
        bits=64,
        store_dir=tmp_path,
        pool_size=15,
        hamming_backend=spy,
    )

    assert reloaded.is_fitted
    assert reloaded.store.count == 25
    assert reloaded.codes is not None
    assert len(reloaded.codes) == 25

    res = reloaded.query(add_vecs[9], k=3)
    assert spy.calls == 1
    assert res[0]["index"] == 9
    assert res[0]["text"] == "memory_9"


def test_reload_syncs_missing_bitcodes_from_store(tmp_path):
    rng = np.random.default_rng(11)
    dim = 64
    vecs = rng.standard_normal((15, dim)).astype(np.float32)
    texts = [f"item_{i}" for i in range(15)]

    index = LSHMemoryIndex(dim=dim, bits=64, store_dir=tmp_path, pool_size=10)
    index.fit(vecs)
    index.add(vecs[:8], texts=texts[:8])
    del index

    # Append directly to MemmapStore to simulate persisted vectors outpacing codes.npy
    store = MemmapStore(store_dir=tmp_path, dim=dim, dtype=np.float16)
    normed_tail = vecs[8:] / np.linalg.norm(vecs[8:], axis=1, keepdims=True)
    store.append(normed_tail, np.arange(8, 15, dtype=np.float64), texts[8:])
    del store

    spy = SpyHammingBackend()
    reloaded = LSHMemoryIndex(
        dim=dim,
        bits=64,
        store_dir=tmp_path,
        pool_size=10,
        hamming_backend=spy,
    )
    assert reloaded.store.count == 15
    assert reloaded.codes is not None
    assert len(reloaded.codes) == 15

    res = reloaded.query(vecs[12], k=1)
    assert spy.calls == 1
    assert res[0]["index"] == 12
    assert res[0]["text"] == "item_12"

    # Also verify recovery if codes.npy was deleted completely
    (tmp_path / "codes.npy").unlink()
    spy2 = SpyHammingBackend()
    reloaded2 = LSHMemoryIndex(
        dim=dim,
        bits=64,
        store_dir=tmp_path,
        pool_size=10,
        hamming_backend=spy2,
    )
    assert reloaded2.codes is not None
    assert len(reloaded2.codes) == 15
    assert reloaded2.query(vecs[12], k=1)[0]["index"] == 12
    assert spy2.calls == 1


def test_reload_raises_on_mismatched_config(tmp_path):
    rng = np.random.default_rng(21)
    vecs = rng.standard_normal((12, 64)).astype(np.float32)

    # Even before fit(), store dim and raw_dtype mismatches must fail fast
    unfitted_dir = tmp_path / "unfitted"
    idx_unfitted = LSHMemoryIndex(dim=64, bits=64, store_dir=unfitted_dir, raw_dtype=np.float32)
    idx_unfitted.add(vecs)
    del idx_unfitted

    with pytest.raises(ValueError, match="dimension mismatch"):
        LSHMemoryIndex(dim=128, bits=64, store_dir=unfitted_dir, raw_dtype=np.float32)

    with pytest.raises(ValueError, match="dtype mismatch"):
        LSHMemoryIndex(dim=64, bits=64, store_dir=unfitted_dir, raw_dtype=np.float16)

    # After fit(), bits mismatch must also fail fast
    fitted_dir = tmp_path / "fitted"
    vecs_128 = rng.standard_normal((12, 128)).astype(np.float32)
    idx_fitted = LSHMemoryIndex(dim=128, bits=64, store_dir=fitted_dir, raw_dtype=np.float32)
    idx_fitted.fit(vecs_128)
    idx_fitted.add(vecs_128)
    del idx_fitted

    with pytest.raises(ValueError, match="bit-width mismatch"):
        LSHMemoryIndex(dim=128, bits=128, store_dir=fitted_dir, raw_dtype=np.float32)


def test_add_normalizes_unnormalized_vectors_by_default_and_allows_opt_out(tmp_path):
    # Orthogonal / directional vectors with wildly different magnitudes
    dir_target = np.zeros(64, dtype=np.float32)
    dir_target[0] = 1.0

    dir_distractor = np.zeros(64, dtype=np.float32)
    dir_distractor[0] = 0.5
    dir_distractor[1] = np.sqrt(1.0 - 0.25)

    # Give distractor 50x larger magnitude; without normalization dot-product would pick distractor
    vecs = np.vstack([
        dir_target * 0.2,
        dir_distractor * 50.0,
        np.zeros(64, dtype=np.float32),
    ]).astype(np.float32)

    index = LSHMemoryIndex(
        dim=64,
        bits=64,
        store_dir=tmp_path / "norm_on",
        alpha=1.0,
        clock=TurnIndexClock(),
    )
    index.add(vecs, texts=["target", "distractor", "zero"])

    res = index.query(dir_target * 10.0, k=3)
    assert res[0]["text"] == "target"
    assert np.isclose(res[0]["score"], 1.0, atol=1e-4)
    assert res[1]["text"] == "distractor"
    assert np.isclose(res[1]["score"], 0.5, atol=1e-4)
    assert res[2]["text"] == "zero"
    assert np.isclose(res[2]["score"], 0.0, atol=1e-4)

    # Opt-out preserves raw magnitudes
    raw_index = LSHMemoryIndex(
        dim=64,
        bits=64,
        store_dir=tmp_path / "norm_off",
        alpha=1.0,
        normalize=False,
    )
    raw_index.add(vecs[:2], texts=["target", "distractor"])
    raw_res = raw_index.query(dir_target, k=2)
    assert raw_res[0]["text"] == "distractor"
    assert raw_res[0]["score"] > 1.0
