"""Disk-backed storage for raw vectors, timestamps, and O(1)-indexed texts using np.memmap."""

import json
from pathlib import Path
from typing import Any, List, Literal, Optional, Sequence, Tuple, Union, cast
import numpy as np
import numpy.typing as npt


class MemmapStore:
    """Disk-backed storage using memory-mapped arrays for raw vectors, timestamps, and text offsets."""

    def __init__(
        self,
        store_dir: Union[str, Path],
        dim: int = 384,
        dtype: npt.DTypeLike = np.float32,
        initial_capacity: int = 50_000,
    ) -> None:
        """Initialize or reopen a memmap store.

        Args:
            store_dir: Directory path on disk to store data files.
            dim: Embedding dimensionality.
            dtype: Floating point precision for embeddings (float32 or float16).
            initial_capacity: Initial pre-allocated vector slots.
        """
        self.store_dir = Path(store_dir)
        self.store_dir.mkdir(parents=True, exist_ok=True)
        self.dim = dim
        self.dtype = np.dtype(dtype)
        self.capacity = initial_capacity
        self.count = 0

        self.vec_file = self.store_dir / "vectors.bin"
        self.ts_file = self.store_dir / "timestamps.bin"
        self.meta_file = self.store_dir / "meta.json"
        self.texts_file = self.store_dir / "texts.jsonl"
        self.text_data_file = self.store_dir / "texts.dat"
        self.text_offsets_file = self.store_dir / "text_offsets.bin"
        self.deleted_file = self.store_dir / "deleted.bin"
        self.vectors: Optional[np.memmap[Any, Any]] = None
        self.timestamps: Optional[np.memmap[Any, Any]] = None
        self.text_offsets: Optional[np.memmap[Any, Any]] = None
        self.deleted: Optional[np.memmap[Any, Any]] = None
        self.active_count = 0
        self._closed = False

        self._init_or_load()

    def _ensure_open(self) -> None:
        if self._closed:
            raise RuntimeError("MemmapStore is closed")

    def _open_maps(
        self,
    ) -> Tuple[
        np.memmap[Any, Any],
        np.memmap[Any, Any],
        np.memmap[Any, Any],
        np.memmap[Any, Any],
    ]:
        self._ensure_open()
        if (
            self.vectors is None
            or self.timestamps is None
            or self.text_offsets is None
            or self.deleted is None
        ):
            raise RuntimeError("MemmapStore is closed")
        return self.vectors, self.timestamps, self.text_offsets, self.deleted

    @staticmethod
    def _close_memmap(mm: Optional[np.memmap]) -> None:
        if mm is None:
            return
        mm.flush()
        raw_mmap = getattr(mm, "_mmap", None)
        if raw_mmap is not None:
            raw_mmap.close()

    def _init_or_load(self) -> None:
        mode: Literal["r+", "w+"]
        if self.meta_file.exists():
            with open(self.meta_file, "r", encoding="utf-8") as f:
                meta = json.load(f)
            persisted_dim = int(meta["dim"])
            persisted_dtype = np.dtype(meta["dtype"])
            if persisted_dim != self.dim:
                raise ValueError(
                    f"Store dimension mismatch: expected dim={self.dim}, "
                    f"found dim={persisted_dim} in {self.store_dir}"
                )
            if persisted_dtype != self.dtype:
                raise ValueError(
                    f"Store dtype mismatch: expected raw_dtype={self.dtype.name}, "
                    f"found {persisted_dtype.name} in {self.store_dir}"
                )
            self.count = meta["count"]
            self.capacity = meta["capacity"]
            mode = "r+"
        else:
            mode = "w+"

        self.vectors = np.memmap(
            self.vec_file,
            dtype=self.dtype,
            mode=mode,
            shape=(self.capacity, self.dim),
        )
        self.timestamps = np.memmap(
            self.ts_file,
            dtype=np.dtype(np.float64),
            mode=mode,
            shape=(self.capacity,),
        )

        if mode == "w+":
            self.text_offsets = np.memmap(
                self.text_offsets_file,
                dtype=np.int64,
                mode="w+",
                shape=(self.capacity, 2),
            )
            self._save_meta()
        elif self.text_offsets_file.exists():
            self.text_offsets = np.memmap(
                self.text_offsets_file,
                dtype=np.int64,
                mode="r+",
                shape=(self.capacity, 2),
            )
        else:
            # Migrate legacy v0.1.0 jsonl text store into O(1) binary offset index
            self.text_offsets = np.memmap(
                self.text_offsets_file,
                dtype=np.int64,
                mode="w+",
                shape=(self.capacity, 2),
            )
            self._migrate_legacy_texts()

        if mode == "w+" or not self.deleted_file.exists():
            self.deleted = np.memmap(
                self.deleted_file,
                dtype=np.uint8,
                mode="w+",
                shape=(self.capacity,),
            )
        else:
            self.deleted = np.memmap(
                self.deleted_file,
                dtype=np.uint8,
                mode="r+",
                shape=(self.capacity,),
            )
        self.active_count = int(np.count_nonzero(self.deleted[: self.count] == 0)) if self.count > 0 else 0

    def _migrate_legacy_texts(self) -> None:
        """Build binary text data and offset index from a legacy texts.jsonl file."""
        if not self.texts_file.exists() or self.count == 0 or self.text_offsets is None:
            return
        with open(self.texts_file, "r", encoding="utf-8") as src, open(
            self.text_data_file, "wb"
        ) as dst:
            offset = 0
            for idx, line in enumerate(src):
                if idx >= self.capacity:
                    break
                text = json.loads(line)
                encoded = ("" if text is None else str(text)).encode("utf-8")
                length = len(encoded)
                if length > 0:
                    dst.write(encoded)
                    self.text_offsets[idx, 0] = offset
                    self.text_offsets[idx, 1] = length
                    offset += length
        self.text_offsets.flush()

    def _save_meta(self) -> None:
        meta = {
            "count": self.count,
            "dim": self.dim,
            "dtype": self.dtype.name,
            "capacity": self.capacity,
        }
        with open(self.meta_file, "w", encoding="utf-8") as f:
            json.dump(meta, f)

    def _resize(self, needed_capacity: int) -> None:
        """Expand memory mapped file capacity."""
        # Flush and close current memmaps before expanding
        self._close_memmap(self.vectors)
        self._close_memmap(self.timestamps)
        self._close_memmap(self.text_offsets)
        self._close_memmap(self.deleted)
        self.vectors = None
        self.timestamps = None
        self.text_offsets = None
        self.deleted = None

        new_capacity = max(needed_capacity, self.capacity * 2)

        # Reopen with new capacity
        self.vectors = np.memmap(
            self.vec_file,
            dtype=self.dtype,
            mode="r+",
            shape=(new_capacity, self.dim),
        )
        self.timestamps = np.memmap(
            self.ts_file,
            dtype=np.float64,
            mode="r+",
            shape=(new_capacity,),
        )
        self.text_offsets = np.memmap(
            self.text_offsets_file,
            dtype=np.int64,
            mode="r+",
            shape=(new_capacity, 2),
        )
        self.deleted = np.memmap(
            self.deleted_file,
            dtype=np.uint8,
            mode="r+",
            shape=(new_capacity,),
        )
        self.capacity = new_capacity
        self._save_meta()

    def append(
        self,
        vectors: np.ndarray,
        timestamps: np.ndarray,
        texts: Optional[List[str]] = None,
    ) -> np.ndarray:
        """Append vectors, timestamps, and texts to store.

        Args:
            vectors: Embeddings of shape (M, dim).
            timestamps: Array of shape (M,).
            texts: Optional list of M text strings.

        Returns:
            Assigned indices of newly appended items.
        """
        m = len(vectors)
        vectors_mm, timestamps_mm, text_offsets_mm, deleted_mm = self._open_maps()
        if m == 0:
            return np.empty(0, dtype=np.int64)
        if texts is not None and len(texts) != m:
            raise ValueError(f"Expected {m} texts to match vectors, got {len(texts)}")

        if self.count + m > self.capacity:
            self._resize(self.count + m)
            vectors_mm, timestamps_mm, text_offsets_mm, deleted_mm = self._open_maps()

        start = self.count
        end = start + m
        vectors_mm[start:end] = vectors.astype(self.dtype)
        timestamps_mm[start:end] = timestamps
        deleted_mm[start:end] = 0

        if texts is None:
            text_offsets_mm[start:end] = 0
        else:
            encoded_items = [
                ("" if t is None else str(t)).encode("utf-8") for t in texts
            ]
            offsets_batch = np.zeros((m, 2), dtype=np.int64)
            with open(self.text_data_file, "ab") as f:
                cur_offset = f.tell()
                payload_parts = []
                for i, enc in enumerate(encoded_items):
                    length = len(enc)
                    if length > 0:
                        offsets_batch[i, 0] = cur_offset
                        offsets_batch[i, 1] = length
                        payload_parts.append(enc)
                        cur_offset += length
                if payload_parts:
                    f.write(b"".join(payload_parts))
            text_offsets_mm[start:end] = offsets_batch

        self.count = end
        self.active_count += m
        self._save_meta()

        return np.arange(start, end, dtype=np.int64)

    def get_active_mask(self) -> np.ndarray:
        """Return boolean mask of shape (count,) where True marks non-deleted entries."""
        _, _, _, deleted_mm = self._open_maps()
        if self.count == 0:
            return np.empty(0, dtype=bool)
        return cast(np.ndarray, np.asarray(deleted_mm[: self.count] == 0, dtype=bool))

    def mark_deleted(self, indices: Union[int, Sequence[int], np.ndarray]) -> np.ndarray:
        """Mark indices as deleted (idempotent for already-deleted entries).

        Returns:
            Array of indices newly marked as deleted.
        """
        _, _, _, deleted_mm = self._open_maps()
        if isinstance(indices, (int, np.integer)):
            idx_arr = np.array([int(indices)], dtype=np.int64)
        else:
            idx_arr = np.asarray(list(indices) if not isinstance(indices, np.ndarray) else indices, dtype=np.int64).ravel()

        if len(idx_arr) == 0:
            return np.empty(0, dtype=np.int64)

        if np.any((idx_arr < 0) | (idx_arr >= self.count)):
            bad = idx_arr[(idx_arr < 0) | (idx_arr >= self.count)][0]
            raise IndexError(f"Index {int(bad)} out of bounds for store of size {self.count}")

        unique_idx = np.unique(idx_arr)
        newly_mask = deleted_mm[unique_idx] == 0
        newly_deleted = unique_idx[newly_mask]
        if len(newly_deleted) > 0:
            deleted_mm[newly_deleted] = 1
            deleted_mm.flush()
            self.active_count -= int(len(newly_deleted))
        return cast(np.ndarray, newly_deleted)

    def update_entry(
        self,
        index: int,
        vector: Optional[np.ndarray] = None,
        text: Optional[str] = None,
        timestamp: Optional[float] = None,
    ) -> None:
        """Update vector, text, and/or timestamp at an existing active index."""
        vectors_mm, timestamps_mm, text_offsets_mm, deleted_mm = self._open_maps()
        idx = int(index)
        if idx < 0 or idx >= self.count:
            raise IndexError(f"Index {idx} out of bounds for store of size {self.count}")
        if deleted_mm[idx] != 0:
            raise ValueError(f"Cannot update deleted memory at index {idx}")

        if vector is not None:
            vectors_mm[idx] = np.asarray(vector, dtype=self.dtype)
            vectors_mm.flush()
        if timestamp is not None:
            timestamps_mm[idx] = float(timestamp)
            timestamps_mm.flush()
        if text is not None:
            encoded = str(text).encode("utf-8")
            if len(encoded) == 0:
                text_offsets_mm[idx] = 0
            else:
                with open(self.text_data_file, "ab") as f:
                    offset = f.tell()
                    f.write(encoded)
                text_offsets_mm[idx, 0] = offset
                text_offsets_mm[idx, 1] = len(encoded)
            text_offsets_mm.flush()

    def get_vectors(self, indices: np.ndarray) -> np.ndarray:
        """Retrieve vector slice by indices."""
        vectors_mm, _, _, _ = self._open_maps()
        return np.asarray(vectors_mm[indices])

    def get_timestamps(self, indices: np.ndarray) -> np.ndarray:
        """Retrieve timestamp slice by indices."""
        _, timestamps_mm, _, _ = self._open_maps()
        return np.asarray(timestamps_mm[indices])

    def get_texts(self, indices: Union[np.ndarray, Sequence[int]]) -> List[str]:
        """Read specific texts in O(1) per index via binary offset table."""
        _, _, text_offsets_mm, _ = self._open_maps()
        idx_arr = np.asarray(indices, dtype=np.int64)
        if len(idx_arr) == 0:
            return []
        if not self.text_data_file.exists():
            return ["" for _ in idx_arr]

        pairs = text_offsets_mm[idx_arr]
        results: List[str] = []
        with open(self.text_data_file, "rb") as f:
            for offset, length in pairs:
                if length <= 0:
                    results.append("")
                else:
                    f.seek(int(offset))
                    results.append(f.read(int(length)).decode("utf-8"))
        return results

    def flush(self) -> None:
        """Flush changes to physical disk."""
        vectors_mm, timestamps_mm, text_offsets_mm, deleted_mm = self._open_maps()
        vectors_mm.flush()
        timestamps_mm.flush()
        text_offsets_mm.flush()
        deleted_mm.flush()
        self._save_meta()

    def close(self) -> None:
        """Flush and release underlying memory-mapped file handles."""
        if self._closed:
            return
        try:
            self._save_meta()
            self._close_memmap(self.vectors)
            self._close_memmap(self.timestamps)
            self._close_memmap(self.text_offsets)
            self._close_memmap(self.deleted)
        finally:
            self.vectors = None
            self.timestamps = None
            self.text_offsets = None
            self.deleted = None
            self._closed = True

    def __enter__(self) -> "MemmapStore":
        return self

    def __exit__(self, exc_type, exc_val, exc_tb) -> None:
        self.close()
