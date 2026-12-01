"""Behavioral tests for Ticket 2 (#3): NumPy <2.0 compatibility and 64-bit bits validation."""

import numpy as np
import pytest

from lsh_agent_memory import BitwiseCountBackend, LSHMemoryIndex, fit_itq


@pytest.mark.parametrize("bits", [64, 128, 256, 512])
@pytest.mark.parametrize("parallel", [False, True])
def test_lut_fallback_matches_native_bitwise_count(bits, parallel):
    rng = np.random.default_rng(100 + bits)
    n_bytes = bits // 8
    codes = rng.integers(0, 256, size=(200, n_bytes), dtype=np.uint8)
    q_code = rng.integers(0, 256, size=(n_bytes,), dtype=np.uint8)

    min_par = 50 if parallel else 10_000
    native = BitwiseCountBackend(workers=3, min_parallel_size=min_par, use_native_popcount=True)
    fallback = BitwiseCountBackend(workers=3, min_parallel_size=min_par, use_native_popcount=False)

    idx_native, dist_native = native.search(q_code, codes, n=20)
    idx_fallback, dist_fallback = fallback.search(q_code, codes, n=20)

    # Distances must match bit-for-bit; indices must have identical distance ordering
    assert np.array_equal(dist_native, dist_fallback)
    assert np.array_equal(idx_native, idx_fallback)


def test_lsh_index_end_to_end_without_np_bitwise_count(tmp_path, monkeypatch):
    rng = np.random.default_rng(77)
    vecs = rng.standard_normal((40, 128)).astype(np.float32)
    texts = [f"turn_{i}" for i in range(40)]

    native_idx = LSHMemoryIndex(dim=128, bits=128, store_dir=tmp_path / "native", pool_size=15)
    native_idx.fit(vecs[:25])
    native_idx.add(vecs, texts=texts)
    expected = native_idx.query(vecs[14], k=5)

    monkeypatch.delattr(np, "bitwise_count", raising=False)
    assert not hasattr(np, "bitwise_count")

    fallback_idx = LSHMemoryIndex(dim=128, bits=128, store_dir=tmp_path / "fallback", pool_size=15)
    fallback_idx.fit(vecs[:25])
    fallback_idx.add(vecs, texts=texts)
    actual = fallback_idx.query(vecs[14], k=5)

    assert [r["index"] for r in actual] == [r["index"] for r in expected]
    assert actual[0]["index"] == 14
    assert actual[0]["text"] == "turn_14"


@pytest.mark.parametrize("bad_bits", [0, -64, 8, 16, 24, 96])
def test_invalid_bits_fails_fast(tmp_path, bad_bits):
    store_dir = tmp_path / f"bad_{bad_bits}"
    with pytest.raises(ValueError, match="multiple of 64"):
        LSHMemoryIndex(dim=128, bits=bad_bits, store_dir=store_dir)
    assert not store_dir.exists()

    X = np.ones((10, 128), dtype=np.float32)
    with pytest.raises(ValueError, match="multiple of 64"):
        fit_itq(X, bits=bad_bits)


def test_bits_exceeding_dim_fails_fast(tmp_path):
    store_dir = tmp_path / "too_wide"
    with pytest.raises(ValueError, match="dim"):
        LSHMemoryIndex(dim=64, bits=128, store_dir=store_dir)
    assert not store_dir.exists()

    X = np.ones((10, 64), dtype=np.float32)
    with pytest.raises(ValueError, match="bits"):
        fit_itq(X, bits=128)


def test_hamming_backend_rejects_non_64bit_aligned_codes():
    backend = BitwiseCountBackend(workers=1)
    bad_codes = np.zeros((5, 3), dtype=np.uint8)
    bad_q = np.zeros((3,), dtype=np.uint8)
    with pytest.raises(ValueError, match="64 bits"):
        backend.search(bad_q, bad_codes, n=2)
