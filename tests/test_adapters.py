"""Behavioral tests for Ticket 6 (#7): LangChain VectorStore and Llama.cpp adapters."""

import importlib
import sys
import types
from dataclasses import dataclass, field
from typing import Any, Dict, List

import numpy as np

from lsh_agent_memory import BitwiseCountBackend, LSHMemoryIndex, TurnIndexClock
from lsh_agent_memory.adapters import LSHVectorStore, LlamaCppMemoryInjector


def _deterministic_embed(texts: List[str]) -> np.ndarray:
    """Deterministic 64-dim unit embeddings keyed on text content."""
    vecs = []
    for text in texts:
        rng = np.random.default_rng(abs(hash(text)) % (2**32))
        v = rng.standard_normal(64).astype(np.float32)
        v /= np.linalg.norm(v)
        vecs.append(v)
    return np.vstack(vecs)


def test_lsh_vector_store_documents_from_texts_and_delete(tmp_path):
    texts = [
        "User likes black coffee every morning.",
        "Project uses 128-bit ITQ locality-sensitive hashing.",
        "Weekly standup is on Monday at 09:00.",
    ]
    metadatas = [{"timestamp": 10.0}, {"timestamp": 20.0}, {"timestamp": 30.0}]

    store = LSHVectorStore.from_texts(
        texts=texts,
        embedding=_deterministic_embed,
        metadatas=metadatas,
        store_dir=tmp_path / "lc_store",
        bits=64,
        alpha=1.0,
    )
    try:
        assert store.index.dim == 64
        assert store.index.active_count == 3

        docs_with_scores = store.similarity_search_with_score(texts[1], k=2)
        assert len(docs_with_scores) == 2
        top_doc, top_score = docs_with_scores[0]
        assert top_doc.page_content == texts[1]
        assert top_doc.metadata["index"] == 1
        assert top_doc.metadata["timestamp"] == 20.0
        assert np.isclose(top_doc.metadata["score"], top_score)
        assert np.isclose(top_score, 1.0, atol=1e-3)

        vec_docs = store.similarity_search_by_vector(_deterministic_embed([texts[0]])[0].tolist(), k=1)
        assert len(vec_docs) == 1
        assert vec_docs[0].page_content == texts[0]

        assert store.delete(["1"]) is True
        assert store.index.active_count == 2
        remaining_docs = store.similarity_search(texts[1], k=5)
        assert all(d.metadata["index"] != 1 for d in remaining_docs)
    finally:
        store.index.close()


def test_lsh_vector_store_langchain_core_contract_and_as_retriever(tmp_path, monkeypatch):
    import lsh_agent_memory.adapters.langchain as lc_mod

    try:
        import langchain_core  # noqa: F401
        has_real_langchain = True
    except ImportError:
        has_real_langchain = False

    if not has_real_langchain:
        # Install minimal compliant langchain_core modules to exercise the real inheritance path
        lc_pkg = types.ModuleType("langchain_core")
        lc_docs = types.ModuleType("langchain_core.documents")
        lc_embs = types.ModuleType("langchain_core.embeddings")
        lc_vs = types.ModuleType("langchain_core.vectorstores")

        @dataclass
        class StubDocument:
            page_content: str
            metadata: Dict[str, Any] = field(default_factory=dict)

        class StubEmbeddings:
            def embed_documents(self, texts: List[str]) -> List[List[float]]:
                raise NotImplementedError

            def embed_query(self, text: str) -> List[float]:
                raise NotImplementedError

        class StubRetriever:
            def __init__(self, vs: Any, search_kwargs: Dict[str, Any]) -> None:
                self.vs = vs
                self.search_kwargs = search_kwargs

            def invoke(self, query: str) -> List[StubDocument]:
                return self.vs.similarity_search(query, **self.search_kwargs)

        class StubVectorStore:
            def as_retriever(self, **kwargs: Any) -> StubRetriever:
                return StubRetriever(self, kwargs.get("search_kwargs", {}))

        lc_docs.Document = StubDocument
        lc_embs.Embeddings = StubEmbeddings
        lc_vs.VectorStore = StubVectorStore

        monkeypatch.setitem(sys.modules, "langchain_core", lc_pkg)
        monkeypatch.setitem(sys.modules, "langchain_core.documents", lc_docs)
        monkeypatch.setitem(sys.modules, "langchain_core.embeddings", lc_embs)
        monkeypatch.setitem(sys.modules, "langchain_core.vectorstores", lc_vs)
        lc_mod = importlib.reload(lc_mod)

    try:
        from langchain_core.documents import Document
        from langchain_core.embeddings import Embeddings
        from langchain_core.vectorstores import VectorStore

        class MockEmbeddings(Embeddings):
            def embed_documents(self, texts: List[str]) -> List[List[float]]:
                return _deterministic_embed(texts).tolist()

            def embed_query(self, text: str) -> List[float]:
                return _deterministic_embed([text])[0].tolist()

        with LSHMemoryIndex(dim=64, bits=64, store_dir=tmp_path / "retriever_store", alpha=1.0) as idx:
            store = lc_mod.LSHVectorStore(index=idx, embedding=MockEmbeddings())
            assert isinstance(store, VectorStore)

            ids = store.add_texts(["alpha topic", "beta topic"])
            assert ids == ["0", "1"]

            retriever = store.as_retriever(search_kwargs={"k": 1})
            docs = retriever.invoke("alpha topic")
            assert len(docs) == 1
            assert isinstance(docs[0], Document)
            assert docs[0].page_content == "alpha topic"
    finally:
        if not has_real_langchain:
            monkeypatch.undo()
            importlib.reload(lc_mod)


class PoolSpyBackend:
    """Spy HammingBackend recording candidate pool sizes passed to search."""

    def __init__(self) -> None:
        self._inner = BitwiseCountBackend(workers=1)
        self.requested_pools: List[int] = []

    def search(self, q_code: np.ndarray, codes: np.ndarray, n: int):
        self.requested_pools.append(int(n))
        return self._inner.search(q_code, codes, n)


def test_llamacpp_injector_english_defaults_custom_templates_and_pool_n(tmp_path):
    rng = np.random.default_rng(4242)
    vecs = rng.standard_normal((10, 64)).astype(np.float32)
    texts = [f"Episodic fact {i}" for i in range(10)]

    spy = PoolSpyBackend()
    clock = TurnIndexClock(start_turn=0.0)
    with LSHMemoryIndex(
        dim=64,
        bits=64,
        store_dir=tmp_path / "llama",
        clock=clock,
        pool_size=8,
        hamming_backend=spy,
    ) as index:
        index.fit(vecs)
        for i, text in enumerate(texts):
            clock.current_turn = float(i)
            index.add(vecs[i : i + 1], texts=[text])

        injector = LlamaCppMemoryInjector(index=index, max_context_tokens=128, chars_per_token=4.0)
        prompt = injector.format_prompt(
            user_message="What do you remember?",
            query_vec=vecs[2],
            k=3,
            pool_n=4,
        )

        assert spy.requested_pools[-1] == 4
        assert "You are a helpful AI assistant" in prompt
        assert "### Relevant Episodic Memories:" in prompt
        assert "### Current Conversation:" in prompt
        assert "User: What do you remember?" in prompt
        assert "- [Turn 2] Episodic fact 2" in prompt

        custom_prompt = injector.format_prompt(
            user_message="Ping",
            query_vec=vecs[0],
            k=1,
            system_prefix="Custom system.",
            memory_header="## History",
            conversation_header="## Now",
            memory_line_template="* (t={timestamp}) {text}",
        )
        assert custom_prompt.startswith("Custom system.")
        assert "## History" in custom_prompt
        assert "* (t=" in custom_prompt
        assert "## Now" in custom_prompt

        # Tight token budget drops memories cleanly when even a single line exceeds budget
        tight_injector = LlamaCppMemoryInjector(index=index, max_context_tokens=2, chars_per_token=4.0)
        tight_prompt = tight_injector.format_prompt("Hi", vecs[0], k=3)
        assert "### Relevant Episodic Memories:" not in tight_prompt
