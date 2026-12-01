"""LangChain VectorStore-compatible adapter for LSHMemoryIndex."""

from dataclasses import dataclass, field
from typing import Any, Callable, Dict, Iterable, List, Optional, Sequence, Tuple, Union
import numpy as np

from lsh_agent_memory.core.index import LSHMemoryIndex

try:
    from langchain_core.documents import Document
    from langchain_core.embeddings import Embeddings
    from langchain_core.vectorstores import VectorStore

    _HAS_LANGCHAIN = True
except ImportError:  # pragma: no cover - exercised when langchain-core is absent
    _HAS_LANGCHAIN = False

    @dataclass
    class Document:  # type: ignore[no-redef]
        """Minimal Document fallback when langchain-core is not installed."""

        page_content: str
        metadata: Dict[str, Any] = field(default_factory=dict)

    class Embeddings:  # type: ignore[no-redef]
        """Placeholder type when langchain-core is not installed."""

    class VectorStore:  # type: ignore[no-redef]
        """Minimal base fallback when langchain-core is not installed."""


class LSHVectorStore(VectorStore):
    """LangChain VectorStore adapter backed by LSHMemoryIndex."""

    def __init__(
        self,
        index: LSHMemoryIndex,
        embedding_fn: Optional[Union[Callable[[List[str]], np.ndarray], Embeddings]] = None,
        *,
        embedding: Optional[Union[Callable[[List[str]], np.ndarray], Embeddings]] = None,
    ) -> None:
        """Initialize LangChain VectorStore adapter.

        Args:
            index: Underlying LSHMemoryIndex instance.
            embedding_fn: Callable ``(List[str]) -> np.ndarray`` or LangChain ``Embeddings``.
            embedding: Alias for ``embedding_fn`` matching LangChain conventions.
        """
        self.index = index
        self.embedding_fn = embedding if embedding is not None else embedding_fn

    @property
    def embeddings(self) -> Optional[Any]:
        """Return the configured embedding model or callable."""
        return self.embedding_fn

    def _embed_texts(self, texts: List[str]) -> np.ndarray:
        if self.embedding_fn is None:
            raise ValueError("embedding_fn (or Embeddings) is required to embed texts")
        if hasattr(self.embedding_fn, "embed_documents"):
            vecs = self.embedding_fn.embed_documents(texts)  # type: ignore[union-attr]
        else:
            vecs = self.embedding_fn(texts)  # type: ignore[misc]
        return np.asarray(vecs, dtype=np.float32)

    def _embed_query(self, query: str) -> np.ndarray:
        if self.embedding_fn is None:
            raise ValueError("embedding_fn (or Embeddings) is required to embed query text")
        if hasattr(self.embedding_fn, "embed_query"):
            vec = self.embedding_fn.embed_query(query)  # type: ignore[union-attr]
            return np.asarray(vec, dtype=np.float32)
        return np.asarray(self.embedding_fn([query])[0], dtype=np.float32)  # type: ignore[misc]

    @staticmethod
    def _to_documents_with_scores(
        results: List[Dict[str, Any]],
    ) -> List[Tuple[Document, float]]:
        docs_with_scores: List[Tuple[Document, float]] = []
        for item in results:
            score = float(item["score"])
            doc = Document(
                page_content=item["text"],
                metadata={
                    "index": int(item["index"]),
                    "score": score,
                    "timestamp": float(item["timestamp"]),
                },
            )
            docs_with_scores.append((doc, score))
        return docs_with_scores

    def add_texts(
        self,
        texts: Iterable[str],
        metadatas: Optional[List[dict]] = None,
        *,
        ids: Optional[List[str]] = None,
        **kwargs: Any,
    ) -> List[str]:
        """Add texts to the memory index via the configured embedding function."""
        text_list = list(texts)
        if not text_list:
            return []
        if metadatas is not None and len(metadatas) != len(text_list):
            raise ValueError(
                f"Expected {len(text_list)} metadatas to match texts, got {len(metadatas)}"
            )

        vectors = self._embed_texts(text_list)
        timestamps = None
        if metadatas is not None:
            timestamps = np.array(
                [m.get("timestamp", self.index.clock.now()) for m in metadatas],
                dtype=np.float64,
            )

        assigned = self.index.add(vectors, texts=text_list, timestamps=timestamps)
        return [str(int(idx)) for idx in assigned]

    def similarity_search_with_score(
        self,
        query: str,
        k: int = 4,
        **kwargs: Any,
    ) -> List[Tuple[Document, float]]:
        """Search similar memories by text and return ``(Document, score)`` pairs."""
        vec = self._embed_query(query)
        return self.similarity_search_by_vector_with_relevance_scores(vec, k=k, **kwargs)

    def similarity_search(
        self,
        query: str,
        k: int = 4,
        **kwargs: Any,
    ) -> List[Document]:
        """Search similar memories given a query text string."""
        return [doc for doc, _ in self.similarity_search_with_score(query, k=k, **kwargs)]

    def similarity_search_by_vector(
        self,
        embedding: Union[Sequence[float], np.ndarray],
        k: int = 4,
        **kwargs: Any,
    ) -> List[Document]:
        """Search similar memories given a vector embedding."""
        return [
            doc
            for doc, _ in self.similarity_search_by_vector_with_relevance_scores(
                embedding, k=k, **kwargs
            )
        ]

    def similarity_search_by_vector_with_relevance_scores(
        self,
        embedding: Union[Sequence[float], np.ndarray],
        k: int = 4,
        **kwargs: Any,
    ) -> List[Tuple[Document, float]]:
        """Search similar memories given a vector embedding and return scores."""
        vec = np.asarray(embedding, dtype=np.float32)
        pool_n = kwargs.get("pool_n")
        results = self.index.query(vec, k=k, pool_n=pool_n)
        return self._to_documents_with_scores(results)

    def delete(
        self,
        ids: Optional[List[Union[str, int]]] = None,
        **kwargs: Any,
    ) -> Optional[bool]:
        """Soft-delete stored memories by ID."""
        if not ids:
            return True
        parsed_ids = [int(item) for item in ids]
        self.index.delete(parsed_ids)
        return True

    @classmethod
    def from_texts(
        cls,
        texts: List[str],
        embedding: Union[Callable[[List[str]], np.ndarray], Embeddings],
        metadatas: Optional[List[dict]] = None,
        **kwargs: Any,
    ) -> "LSHVectorStore":
        """Construct an ``LSHVectorStore`` and populate it from texts."""
        index = kwargs.pop("index", None)
        if index is None:
            dim = kwargs.pop("dim", None)
            if dim is None:
                if texts:
                    if hasattr(embedding, "embed_query"):
                        probe = np.asarray(embedding.embed_query(texts[0]), dtype=np.float32)  # type: ignore[union-attr]
                    else:
                        probe = np.asarray(embedding([texts[0]])[0], dtype=np.float32)  # type: ignore[misc]
                    dim = int(probe.shape[0])
                else:
                    dim = 384
            index = LSHMemoryIndex(dim=dim, **kwargs)

        store = cls(index=index, embedding_fn=embedding)
        if texts:
            store.add_texts(texts, metadatas=metadatas)
        return store
