"""
test_indexing.py — Validate production ChromaDB vector store connectivity, indexing,
instruction mode detection, metadata filtering, and edge cases.
"""

from __future__ import annotations

import json
from pathlib import Path
from typing import List
import pytest
from langchain_core.embeddings import Embeddings

from src.rag.config import load_config
from src.rag.embeddings.model import get_embeddings
from src.rag.indexing.vector_store import (
    VectorStore,
    detect_instruction_mode,
    rebuild_chroma,
)


class TinyFakeEmb(Embeddings):
    def __init__(self, query_only: bool = False, prompt: str = "search: "):
        self.query_only = query_only
        self.prompt = prompt
        self.encode_kwargs = {"normalize_embeddings": True, "batch_size": 8}
        self.query_encode_kwargs = {"normalize_embeddings": True, "batch_size": 8, "prompt": prompt}
        if not query_only and prompt:
            self.encode_kwargs["prompt"] = prompt

    def embed_documents(self, texts: List[str]) -> List[List[float]]:
        return [[0.1 * ((i % 5) + 1)] * 8 for i, _ in enumerate(texts)]

    def embed_query(self, text: str) -> List[float]:
        return [0.1] * 8


# ---------------------------------------------------------------------------
# Unit tests for detect_instruction_mode
# ---------------------------------------------------------------------------

def test_detect_instruction_mode_query_only():
    emb = TinyFakeEmb(query_only=True)
    assert detect_instruction_mode(emb) == "query_only"


def test_detect_instruction_mode_uniform():
    emb = TinyFakeEmb(query_only=False)
    assert detect_instruction_mode(emb) == "uniform"


def test_detect_instruction_mode_none_or_plain():
    assert detect_instruction_mode(None) is None
    plain = object()
    assert detect_instruction_mode(plain) is None


# ---------------------------------------------------------------------------
# Edge case handling in VectorStore and rebuild_chroma
# ---------------------------------------------------------------------------

def test_vector_store_empty_or_zero_k_returns_cleanly(tmp_path):
    store = rebuild_chroma([], TinyFakeEmb(), tmp_path / "empty_chroma", "fake-model", collection_name="test_col")
    vs = VectorStore(tmp_path / "empty_chroma", TinyFakeEmb(), collection_name="test_col")
    assert vs.count() == 0
    assert vs.similarity_search_with_score("any", k=5) == []
    assert vs.similarity_search_with_score("any", k=0) == []
    assert vs.similarity_search_with_score("", k=5) == []
    assert vs.similarity_search_by_vector([0.1] * 8, k=5) == []
    assert vs.similarity_search_by_vector([], k=5) == []


def test_vector_store_k_larger_than_count(tmp_path):
    chunks = [{"chunk_id": "c1", "text": "only chunk"}]
    rebuild_chroma(chunks, TinyFakeEmb(), tmp_path / "single_chroma", "fake-model", collection_name="test_col")
    vs = VectorStore(tmp_path / "single_chroma", TinyFakeEmb(), collection_name="test_col")
    assert vs.count() == 1
    res = vs.similarity_search_with_score("query", k=10)
    assert len(res) == 1
    assert res[0][0].metadata["chunk_id"] == "c1"


def test_vector_store_instruction_mode_mismatch_warning(tmp_path):
    chunks = [{"chunk_id": "c1", "text": "some text"}]
    # Rebuild as query_only
    rebuild_chroma(
        chunks,
        TinyFakeEmb(query_only=True),
        tmp_path / "warn_chroma",
        "fake-model",
        collection_name="test_col",
        instruction_mode="query_only",
    )

    # Open with uniform embeddings -> should trigger warning
    with pytest.warns(UserWarning, match="instruction_mode='query_only', but runtime embeddings use 'uniform'"):
        _ = VectorStore(tmp_path / "warn_chroma", TinyFakeEmb(query_only=False), collection_name="test_col")


def test_rebuild_chroma_batched_parity(tmp_path):
    """Verify rebuild_chroma indexes chunks in safe batches with 1:1 ID and text parity."""
    chunks = [
        {
            "chunk_id": f"book-c{i:04d}",
            "parent_id": f"book-parent-{i // 2:04d}",
            "slug": "book",
            "chunk_type": "text",
            "chapter_no": 1,
            "min_page_no": 1,
            "max_page_no": 1,
            "min_pdf_idx": 0,
            "max_pdf_idx": 0,
            "section_title": "1.1 Intro",
            "headings": ["1.1 Intro"],
            "word_count": 3,
            "text": f"Sample textbook chunk number {i}.",
        }
        for i in range(40)
    ]
    store = rebuild_chroma(
        chunks,
        TinyFakeEmb(query_only=True),
        tmp_path / "chroma",
        "tiny-fake",
        collection_name="test_col",
        instruction_mode="query_only",
    )
    assert store._collection.count() == 40
    meta = store._collection.metadata
    assert meta.get("instruction_mode") == "query_only"
    assert meta.get("embedding_model") == "tiny-fake"

    got = store._collection.get(include=["documents"])
    assert set(got["ids"]) == {c["chunk_id"] for c in chunks}
    for cid, doc in zip(got["ids"], got["documents"]):
        expected = next(c["text"] for c in chunks if c["chunk_id"] == cid)
        assert doc == expected


def test_rebuild_chroma_invalid_instruction_mode(tmp_path):
    with pytest.raises(ValueError, match="Invalid instruction_mode"):
        rebuild_chroma([], TinyFakeEmb(), tmp_path / "bad_mode", "tiny-fake", instruction_mode="invalid")


# ---------------------------------------------------------------------------
# Integration tests (require production data/chroma_v2)
# ---------------------------------------------------------------------------

def _resolve_chroma_path(config):
    chroma_path = Path(config.paths.chroma)
    # In worktrees, data/ is not copied; fall back to main repo data if empty
    if not (chroma_path / "chroma.sqlite3").exists() or (chroma_path / "chroma.sqlite3").stat().st_size < 1000000:
        main_chroma = Path("c:/Users/kmadh/OneDrive/Desktop/rag") / config.raw["PATHS"]["chroma"]
        if main_chroma.exists():
            return main_chroma
    return chroma_path


def _resolve_chunks_path(config):
    chunks_path = Path(config.paths.chunks)
    if not chunks_path.exists():
        main_chunks = Path("c:/Users/kmadh/OneDrive/Desktop/rag/data/chunks.jsonl")
        if main_chunks.exists():
            return main_chunks
    return chunks_path


@pytest.mark.integration
def test_vector_store_connection():
    config = load_config()
    embeddings = get_embeddings(config)
    chroma_path = _resolve_chroma_path(config)
    store = VectorStore(chroma_path, embeddings, collection_name="textbooks")

    count = store.count()
    assert count > 0, "ChromaDB collection must not be empty"

    chunks_path = _resolve_chunks_path(config)
    expected_chunks = []
    with open(chunks_path, "r", encoding="utf-8") as f:
        for line in f:
            if line.strip():
                expected_chunks.append(json.loads(line))

    expected_count = len(expected_chunks)
    assert count == expected_count, f"Expected {expected_count} chunks, found {count}"

    stored = store.store._collection.get(include=["documents", "metadatas"])
    stored_ids = stored.get("ids", [])
    stored_docs = stored.get("documents", [])
    assert len(stored_ids) == expected_count
    assert len(set(stored_ids)) == expected_count
    expected_by_id = {c["chunk_id"]: c["text"] for c in expected_chunks}
    assert set(stored_ids) == set(expected_by_id.keys())
    for cid, doc in zip(stored_ids, stored_docs):
        assert doc == expected_by_id[cid], f"Text mismatch in ChromaDB for {cid}"


@pytest.mark.integration
def test_vector_store_similarity_search():
    config = load_config()
    embeddings = get_embeddings(config)
    chroma_path = _resolve_chroma_path(config)
    store = VectorStore(chroma_path, embeddings, collection_name="textbooks")

    results = store.similarity_search_with_score("reinforcement learning problem", k=3)
    assert len(results) == 3

    doc, dist = results[0]
    assert len(doc.page_content) > 0
    assert "chunk_id" in doc.metadata
    assert dist >= 0.0


@pytest.mark.integration
def test_vector_store_metadata_filtering():
    config = load_config()
    embeddings = get_embeddings(config)
    chroma_path = _resolve_chroma_path(config)
    store = VectorStore(chroma_path, embeddings, collection_name="textbooks")

    results = store.similarity_search_with_score(
        "value functions",
        k=3,
        filter={"chapter_no": 3},
    )
    assert len(results) > 0
    for doc, _ in results:
        assert doc.metadata.get("chapter_no") == 3


@pytest.mark.integration
def test_embeddings_batch_size_bounded():
    """Verify CPU embedding configuration enforces bounded batch size to prevent OOM."""
    config = load_config()
    emb = get_embeddings(config)
    assert emb.encode_kwargs.get("batch_size", 0) <= 16
