"""Behavioral tests for Ticket 3 (#4): O(1) indexed text storage and mixed texts=None alignment."""

import json
import numpy as np
import pytest

from lsh_agent_memory import LSHMemoryIndex, MemmapStore


def test_mixed_texts_none_stays_aligned_across_reload(tmp_path):
    rng = np.random.default_rng(303)
    dim = 64
    vecs = rng.standard_normal((9, dim)).astype(np.float32)

    index = LSHMemoryIndex(dim=dim, bits=64, store_dir=tmp_path, pool_size=9, alpha=1.0)
    index.fit(vecs)
    index.add(vecs[0:3], texts=["t0", "t1", "t2"])
    index.add(vecs[3:6], texts=None)
    index.add(vecs[6:9], texts=["t6", "", "t8\nbaris\n🚀"])

    expected = {
        0: "t0",
        4: "",
        6: "t6",
        7: "",
        8: "t8\nbaris\n🚀",
    }

    for i, exp_text in expected.items():
        res = index.query(vecs[i], k=1)
        assert res[0]["index"] == i
        assert res[0]["text"] == exp_text

    reloaded = LSHMemoryIndex(dim=dim, bits=64, store_dir=tmp_path, pool_size=9, alpha=1.0)
    for i, exp_text in expected.items():
        res = reloaded.query(vecs[i], k=1)
        assert res[0]["index"] == i
        assert res[0]["text"] == exp_text


def test_text_offsets_survive_store_resizes_and_arbitrary_order_reads(tmp_path):
    rng = np.random.default_rng(404)
    dim = 16
    store = MemmapStore(store_dir=tmp_path, dim=dim, dtype=np.float32, initial_capacity=4)

    # Append multiple batches forcing several _resize() expansions
    for batch_idx in range(10):
        vecs = rng.standard_normal((15, dim)).astype(np.float32)
        ts = np.arange(batch_idx * 15, (batch_idx + 1) * 15, dtype=np.float64)
        if batch_idx % 2 == 0:
            texts = [f"b{batch_idx}_item{j}" for j in range(15)]
        else:
            texts = None
        store.append(vecs, ts, texts=texts)

    assert store.count == 150
    store.flush()
    del store

    reopened = MemmapStore(store_dir=tmp_path, dim=dim, dtype=np.float32)
    assert reopened.count == 150
    fetched = reopened.get_texts(np.array([149, 120, 20, 14, 0]))
    assert fetched == ["", "b8_item0", "", "b0_item14", "b0_item0"]


def test_legacy_v010_jsonl_store_migrates_cleanly_on_load(tmp_path):
    rng = np.random.default_rng(505)
    dim = 64
    capacity = 16
    legacy_vecs = rng.standard_normal((4, dim)).astype(np.float32)
    legacy_vecs /= np.linalg.norm(legacy_vecs, axis=1, keepdims=True)
    legacy_texts = ["legacy zero", "legacy one", "legacy two", "legacy three"]

    # Construct raw v0.1.0 layout on disk (without text_offsets.bin or texts.dat)
    vec_mm = np.memmap(tmp_path / "vectors.bin", dtype=np.float32, mode="w+", shape=(capacity, dim))
    vec_mm[:4] = legacy_vecs
    vec_mm.flush()
    del vec_mm

    ts_mm = np.memmap(tmp_path / "timestamps.bin", dtype=np.float64, mode="w+", shape=(capacity,))
    ts_mm[:4] = np.array([1.0, 2.0, 3.0, 4.0])
    ts_mm.flush()
    del ts_mm

    with open(tmp_path / "meta.json", "w", encoding="utf-8") as f:
        json.dump({"count": 4, "dim": dim, "dtype": "float32", "capacity": capacity}, f)

    with open(tmp_path / "texts.jsonl", "w", encoding="utf-8") as f:
        for t in legacy_texts:
            f.write(json.dumps(t, ensure_ascii=False) + "\n")

    # Open via LSHMemoryIndex (v0.1.0 stores defaulted to float32), verify legacy texts work, then append new ones
    index = LSHMemoryIndex(dim=dim, bits=64, store_dir=tmp_path, raw_dtype=np.float32, alpha=1.0)
    assert index.query(legacy_vecs[2], k=1)[0]["text"] == "legacy two"

    new_vecs = rng.standard_normal((2, dim)).astype(np.float32)
    index.add(new_vecs, texts=["new four", "new five"])
    del index

    reloaded = LSHMemoryIndex(dim=dim, bits=64, store_dir=tmp_path, raw_dtype=np.float32, alpha=1.0)
    assert reloaded.query(legacy_vecs[1], k=1)[0]["text"] == "legacy one"
    assert reloaded.query(new_vecs[1], k=1)[0]["text"] == "new five"


def test_mismatched_texts_length_raises_without_mutating_count(tmp_path):
    rng = np.random.default_rng(606)
    vecs = rng.standard_normal((3, 64)).astype(np.float32)
    index = LSHMemoryIndex(dim=64, bits=64, store_dir=tmp_path)

    with pytest.raises(ValueError, match="texts"):
        index.add(vecs, texts=["only_one"])

    assert index.store.count == 0
