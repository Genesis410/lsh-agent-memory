# Changelog

All notable changes to `lsh-agent-memory` are documented in this file.

## [0.1.1] - 2026-12-01

### Added
- O(1) indexed binary text storage (`texts.dat` + `text_offsets.bin`) with automatic migration for legacy v0.1.0 `texts.jsonl` stores.
- Soft-delete tombstones (`LSHMemoryIndex.delete`, `active_count`) and in-place entry updates (`LSHMemoryIndex.update`).
- Deterministic resource cleanup (`close()`, context-manager `__enter__`/`__exit__`) and in-process thread safety (`threading.RLock`).
- Vectorized 8-bit LUT popcount fallback in `BitwiseCountBackend` for NumPy `<2.0` compatibility alongside NumPy `>=2.0` `np.bitwise_count`.
- PEP 561 `py.typed` marker, `ruff` & `mypy` configuration, and GitHub Actions CI matrix across Python 3.10–3.14 (Linux & Windows).

### Changed
- Default `raw_dtype` on `LSHMemoryIndex` aligned to `np.float16` (with `np.float32` still configurable).
- `LSHMemoryIndex.add` and `fit` now L2-normalize input vectors by default (`normalize=True`).
- `LSHVectorStore` now subclasses `langchain_core.vectorstores.VectorStore` when installed, returning `Document` objects and supporting `as_retriever()`, `from_texts()`, `similarity_search_with_score()`, and `delete()`.
- `LlamaCppMemoryInjector` now defaults to neutral English prompt sections, supports custom formatting templates, and forwards `pool_n`.

### Fixed
- Persisted `codes.npy` on `add()` and automatically synced missing bitcodes on reload so LSH search persists across restarts.
- Enforced strict config validation (`dim`, `bits`, `raw_dtype`) on reload and consistent 64-bit multiple validation on `bits` at initialization and fit time.

## [0.1.0] - 2026-11-02

### Added
- Initial PyPI release of `lsh-agent-memory` with ITQ data-dependent LSH, SIMD POPCNT Hamming scan, `np.memmap` storage, and episodic recency decay.
