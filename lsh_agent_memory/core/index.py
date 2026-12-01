"""Main LSH Episodic Memory Index orchestrator."""

import json
import os
from pathlib import Path
import threading
from typing import Any, Dict, List, Optional, Sequence, Union
import numpy as np
import numpy.typing as npt

from lsh_agent_memory.core.clock import Clock, TurnIndexClock
from lsh_agent_memory.core.hasher import encode, fit_itq
from lsh_agent_memory.core.hamming import BitwiseCountBackend, HammingBackend
from lsh_agent_memory.core.scorer import EpisodicScorer
from lsh_agent_memory.core.store import MemmapStore


class LSHMemoryIndex:
    """Episodic memory index with data-dependent LSH, memmap store, and recency decay."""

    def __init__(
        self,
        dim: int = 384,
        bits: int = 128,
        store_dir: Union[str, Path] = "./mem_store",
        raw_dtype: npt.DTypeLike = np.float16,
        alpha: float = 0.8,
        half_life: float = 200.0,
        clock: Optional[Clock] = None,
        pool_size: int = 500,
        cold_start_threshold: int = 5_000,
        hamming_backend: Optional[HammingBackend] = None,
        normalize: bool = True,
    ) -> None:
        """Initialize LSHMemoryIndex.

        Args:
            dim: Embedding dimension.
            bits: Bitcode length (e.g. 64 or 128).
            store_dir: Filesystem directory for memmap store.
            raw_dtype: Precision for raw vectors (float16 default or float32).
            alpha: Relevance weighting (1.0 = pure semantic).
            half_life: Recency half-life.
            clock: Time clock implementation.
            pool_size: Candidate count N retrieved by Hamming search.
            cold_start_threshold: Minimum vector count to trigger automatic ITQ fit.
            hamming_backend: Custom Hamming search backend.
            normalize: L2-normalize vectors on fit and add by default.
        """
        if dim <= 0:
            raise ValueError(f"dim must be positive, got {dim}")
        if bits <= 0 or bits % 64 != 0:
            raise ValueError(f"bits must be a positive multiple of 64, got {bits}")
        if dim < bits:
            raise ValueError(f"dim ({dim}) must be >= bits ({bits})")

        self.dim = dim
        self.bits = bits
        self.store_dir = Path(store_dir)
        self.raw_dtype = np.dtype(raw_dtype)
        self.pool_size = pool_size
        self.cold_start_threshold = cold_start_threshold
        self.normalize = normalize
        self._lock = threading.RLock()
        self._closed = False

        self.clock = clock if clock is not None else TurnIndexClock()
        self.scorer = EpisodicScorer(alpha=alpha, half_life=half_life, clock=self.clock)
        self.store = MemmapStore(
            store_dir=self.store_dir,
            dim=self.dim,
            dtype=self.raw_dtype,
        )
        self.hamming = hamming_backend or BitwiseCountBackend()

        self.mu: Optional[np.ndarray] = None
        self.W: Optional[np.ndarray] = None
        self.codes: Optional[np.ndarray] = None  # (N, bits // 8) uint8 in RAM
        self.is_fitted = False

        try:
            self._check_and_load_existing_index()
        except Exception:
            self.store.close()
            raise

    def _ensure_open(self) -> None:
        if self._closed:
            raise RuntimeError("LSHMemoryIndex is closed")

    def close(self) -> None:
        """Flush state, release memmap handles, and shut down worker threads."""
        with self._lock:
            if self._closed:
                return
            try:
                if self.is_fitted:
                    self.save_index_state()
                self.store.close()
                close_hamming = getattr(self.hamming, "close", None)
                if callable(close_hamming):
                    close_hamming()
            finally:
                self._closed = True

    def __enter__(self) -> "LSHMemoryIndex":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()

    @staticmethod
    def _l2_normalize_batch(vectors: np.ndarray) -> np.ndarray:
        """L2-normalize a 2D batch of vectors in float32, preserving zero rows."""
        vecs = np.array(vectors, dtype=np.float32, copy=True)
        norms = np.linalg.norm(vecs, axis=1, keepdims=True)
        nonzero = norms[:, 0] > 0
        if np.any(nonzero):
            vecs[nonzero] /= norms[nonzero]
        return vecs

    def _encode_range(self, start: int, end: int, chunk: int = 50_000) -> np.ndarray:
        """Encode persisted vectors in [start, end) into bitcodes without loading all at once."""
        if end <= start:
            return np.empty((0, self.bits // 8), dtype=np.uint8)
        assert self.mu is not None and self.W is not None
        parts = []
        for offset in range(start, end, chunk):
            stop = min(offset + chunk, end)
            vecs = self.store.get_vectors(np.arange(offset, stop))
            parts.append(encode(vecs, self.mu, self.W))
        return np.vstack(parts) if len(parts) > 1 else parts[0]

    def _save_codes(self) -> None:
        """Atomically persist RAM bitcodes to codes.npy."""
        if self.codes is None:
            return
        tmp_file = self.store_dir / "codes.tmp.npy"
        target_file = self.store_dir / "codes.npy"
        np.save(tmp_file, self.codes)
        os.replace(tmp_file, target_file)

    def _check_and_load_existing_index(self) -> None:
        cfg_file = self.store_dir / "index_config.json"
        mu_file = self.store_dir / "mu.npy"
        w_file = self.store_dir / "W.npy"
        codes_file = self.store_dir / "codes.npy"

        if cfg_file.exists():
            with open(cfg_file, "r", encoding="utf-8") as f:
                cfg = json.load(f)
            cfg_dim = int(cfg["dim"])
            cfg_bits = int(cfg["bits"])
            if cfg_dim != self.dim:
                raise ValueError(
                    f"Index dimension mismatch: expected dim={self.dim}, "
                    f"found dim={cfg_dim} in {self.store_dir}"
                )
            if cfg_bits != self.bits:
                raise ValueError(
                    f"Index bit-width mismatch: expected bits={self.bits}, "
                    f"found bits={cfg_bits} in {self.store_dir}"
                )
            if "raw_dtype" in cfg:
                cfg_dtype = np.dtype(cfg["raw_dtype"])
                if cfg_dtype != self.raw_dtype:
                    raise ValueError(
                        f"Index dtype mismatch: expected raw_dtype={self.raw_dtype.name}, "
                        f"found {cfg_dtype.name} in {self.store_dir}"
                    )

        if cfg_file.exists() and mu_file.exists() and w_file.exists():
            self.mu = np.load(mu_file)
            self.W = np.load(w_file)
            if self.mu.shape != (self.dim,) or self.W.shape != (self.dim, self.bits):
                raise ValueError(
                    f"Persisted projection shape mismatch in {self.store_dir}: "
                    f"mu={self.mu.shape}, W={self.W.shape}, expected ({self.dim},) and ({self.dim}, {self.bits})"
                )
            self.is_fitted = True

            expected_bytes = self.bits // 8
            if codes_file.exists():
                loaded_codes = np.load(codes_file)
                if loaded_codes.ndim == 2 and loaded_codes.shape[1] == expected_bytes:
                    self.codes = loaded_codes

            total = self.store.count
            if self.codes is None:
                self.codes = self._encode_range(0, total)
                self._save_codes()
            elif len(self.codes) < total:
                missing_codes = self._encode_range(len(self.codes), total)
                if len(self.codes) == 0:
                    self.codes = missing_codes
                else:
                    self.codes = np.concatenate([self.codes, missing_codes], axis=0)
                self._save_codes()
            elif len(self.codes) > total:
                self.codes = self.codes[:total]
                self._save_codes()

    def fit(
        self,
        sample_vectors: np.ndarray,
        iters: int = 50,
        seed: int = 0,
        normalize: Optional[bool] = None,
    ) -> None:
        """Train PCA + ITQ projection matrix on sample vectors.

        Args:
            sample_vectors: Representative embeddings of shape (S, dim).
            iters: Number of ITQ rotation iterations.
            seed: RNG seed for reproducible projection.
            normalize: Override index-level normalization for fitting samples.
        """
        with self._lock:
            self._ensure_open()
            sample_arr = np.asarray(sample_vectors)
            if sample_arr.ndim != 2 or sample_arr.shape[1] != self.dim:
                raise ValueError(
                    f"Expected sample_vectors of shape (S, {self.dim}), got {sample_arr.shape}"
                )
            should_norm = self.normalize if normalize is None else normalize
            if should_norm:
                sample_arr = self._l2_normalize_batch(sample_arr)

            self.mu, self.W = fit_itq(sample_arr, bits=self.bits, iters=iters, seed=seed)
            self.is_fitted = True

            # Re-encode all existing vectors in store if any
            if self.store.count > 0:
                self.codes = self._encode_range(0, self.store.count)
            else:
                self.codes = np.empty((0, self.bits // 8), dtype=np.uint8)

            self.save_index_state()

    def save_index_state(self) -> None:
        """Save projection matrix, centering vector, and RAM bitcodes."""
        with self._lock:
            self._ensure_open()
            if not self.is_fitted or self.mu is None or self.W is None:
                return
            np.save(self.store_dir / "mu.npy", self.mu)
            np.save(self.store_dir / "W.npy", self.W)
            self._save_codes()
            cfg = {
                "dim": self.dim,
                "bits": self.bits,
                "raw_dtype": self.raw_dtype.name,
                "pool_size": self.pool_size,
                "is_fitted": self.is_fitted,
            }
            with open(self.store_dir / "index_config.json", "w", encoding="utf-8") as f:
                json.dump(cfg, f)

    def add(
        self,
        vectors: np.ndarray,
        texts: Optional[List[str]] = None,
        timestamps: Optional[np.ndarray] = None,
        normalize: Optional[bool] = None,
    ) -> np.ndarray:
        """Add new vectors and optional metadata to the index.

        Args:
            vectors: Embeddings of shape (M, dim).
            texts: Optional text strings of length M.
            timestamps: Optional array of timestamps. If None, uses clock.now().
            normalize: Override index-level L2 normalization for this batch.

        Returns:
            Assigned indices of newly added items.
        """
        with self._lock:
            self._ensure_open()
            vectors_arr = np.asarray(vectors)
            m = len(vectors_arr) if vectors_arr.ndim >= 1 else 0
            if m == 0:
                return np.empty(0, dtype=np.int64)
            if vectors_arr.ndim != 2 or vectors_arr.shape[1] != self.dim:
                raise ValueError(
                    f"Expected vectors of shape (M, {self.dim}), got {vectors_arr.shape}"
                )

            should_norm = self.normalize if normalize is None else normalize
            if should_norm:
                vectors_arr = self._l2_normalize_batch(vectors_arr)
            vectors_typed = np.asarray(vectors_arr, dtype=self.raw_dtype)

            if timestamps is None:
                now_val = self.clock.now()
                timestamps = np.full(m, now_val, dtype=np.float64)
            else:
                timestamps = np.asarray(timestamps, dtype=np.float64)

            # Append to persistent memmap store
            indices = self.store.append(vectors_typed, timestamps, texts)

            # Update bitcodes and persist to disk
            if self.is_fitted and self.mu is not None and self.W is not None:
                new_codes = encode(vectors_typed, self.mu, self.W)
                if self.codes is None or len(self.codes) == 0:
                    self.codes = new_codes
                else:
                    # ponytail: in-memory codes array using np.concatenate on add. Upgrade path: pre-allocated code buffer with geometric growth.
                    self.codes = np.concatenate([self.codes, new_codes], axis=0)
                self._save_codes()
            elif self.store.active_count >= self.cold_start_threshold:
                # Auto-fit upon reaching active threshold using non-deleted vectors
                active_idx = np.flatnonzero(self.store.get_active_mask())
                sample = self.store.get_vectors(active_idx)
                self.fit(sample, normalize=False)

            return indices

    @property
    def active_count(self) -> int:
        """Number of non-deleted memories currently active in the index."""
        with self._lock:
            self._ensure_open()
            return int(self.store.active_count)

    def delete(self, indices: Union[int, Sequence[int], np.ndarray]) -> int:
        """Soft-delete memories by index (persisted via tombstones).

        Args:
            indices: Single integer index or sequence/array of indices to delete.

        Returns:
            Count of memories newly marked as deleted.
        """
        with self._lock:
            self._ensure_open()
            newly_deleted = self.store.mark_deleted(indices)
            return int(len(newly_deleted))

    def update(
        self,
        index: int,
        vector: Optional[np.ndarray] = None,
        text: Optional[str] = None,
        timestamp: Optional[float] = None,
        normalize: Optional[bool] = None,
    ) -> None:
        """Update an existing active memory's vector, text, and/or timestamp.

        Args:
            index: Existing positional index to update.
            vector: Optional replacement embedding of shape (dim,).
            text: Optional replacement text string.
            timestamp: Optional replacement timestamp.
            normalize: Override index-level L2 normalization if vector is provided.
        """
        with self._lock:
            self._ensure_open()
            vec_typed: Optional[np.ndarray] = None
            if vector is not None:
                vec_arr = np.asarray(vector)
                if vec_arr.ndim != 1 or vec_arr.shape[0] != self.dim:
                    raise ValueError(
                        f"Expected vector of shape ({self.dim},), got {vec_arr.shape}"
                    )
                should_norm = self.normalize if normalize is None else normalize
                if should_norm:
                    vec_arr = self._l2_normalize_batch(vec_arr[np.newaxis, :])[0]
                vec_typed = np.asarray(vec_arr, dtype=self.raw_dtype)

            self.store.update_entry(
                index=index,
                vector=vec_typed,
                text=text,
                timestamp=timestamp,
            )

            if (
                vec_typed is not None
                and self.is_fitted
                and self.codes is not None
                and self.mu is not None
                and self.W is not None
            ):
                self.codes[int(index)] = encode(vec_typed[np.newaxis, :], self.mu, self.W)[0]
                self._save_codes()

    def query(
        self,
        q_vec: np.ndarray,
        k: int = 10,
        pool_n: Optional[int] = None,
    ) -> List[Dict[str, Any]]:
        """Search top-k relevant episodic memories.

        Args:
            q_vec: Query vector of shape (dim,).
            k: Number of final results.
            pool_n: Candidate pool size for Hamming filtering.

        Returns:
            List of result dicts containing id, score, text, and timestamp.
        """
        with self._lock:
            self._ensure_open()
            total = self.store.count
            active_total = self.store.active_count
            if total == 0 or active_total == 0 or k <= 0:
                return []

            q_vec = np.asarray(q_vec, dtype=np.float32)
            norm = np.linalg.norm(q_vec)
            if norm > 0:
                q_vec = q_vec / norm

            # Cold start fallback: Brute-force exact cosine if not yet fitted
            if (
                not self.is_fitted
                or self.codes is None
                or len(self.codes) < total
                or self.mu is None
                or self.W is None
            ):
                active_indices = np.flatnonzero(self.store.get_active_mask())
                if len(active_indices) == 0:
                    return []
                raw_vecs = self.store.get_vectors(active_indices).astype(np.float32)
                ts = self.store.get_timestamps(active_indices)
                scores = self.scorer.score_candidates(q_vec, raw_vecs, ts)
                k_clamped = min(k, len(active_indices))
                top_k_idx = np.argsort(-scores)[:k_clamped]
                sel_idx = active_indices[top_k_idx]
                sel_scores = scores[top_k_idx]
                sel_texts = self.store.get_texts(sel_idx)
                sel_ts = ts[top_k_idx]

                return [
                    {
                        "index": int(sel_idx[i]),
                        "score": float(sel_scores[i]),
                        "text": sel_texts[i],
                        "timestamp": float(sel_ts[i]),
                    }
                    for i in range(k_clamped)
                ]

            # Stage 1: Hamming distance filtering (excluding deleted tombstones)
            q_code = encode(q_vec[np.newaxis, :], self.mu, self.W)[0]
            if active_total == total:
                n_candidates = min(pool_n or self.pool_size, total)
                cand_indices, _ = self.hamming.search(q_code, self.codes[:total], n=n_candidates)
            else:
                active_indices = np.flatnonzero(self.store.get_active_mask())
                if len(active_indices) == 0:
                    return []
                n_candidates = min(pool_n or self.pool_size, len(active_indices))
                rel_cand, _ = self.hamming.search(
                    q_code, self.codes[active_indices], n=n_candidates
                )
                cand_indices = active_indices[rel_cand]

            if len(cand_indices) == 0:
                return []

            # Stage 2: Exact Cosine Re-ranking + Recency Decay
            cand_vecs = self.store.get_vectors(cand_indices).astype(np.float32)
            cand_ts = self.store.get_timestamps(cand_indices)
            scores = self.scorer.score_candidates(q_vec, cand_vecs, cand_ts)

            k_clamped = min(k, len(cand_indices))
            rerank_sort = np.argsort(-scores)[:k_clamped]

            final_indices = cand_indices[rerank_sort]
            final_scores = scores[rerank_sort]
            final_texts = self.store.get_texts(final_indices)
            final_ts = cand_ts[rerank_sort]

            return [
                {
                    "index": int(final_indices[i]),
                    "score": float(final_scores[i]),
                    "text": final_texts[i],
                    "timestamp": float(final_ts[i]),
                }
                for i in range(k_clamped)
            ]
