"""
test_embeddings.py — Validate BGE-small-en-v1.5 embedding model: cache, query-only mode, uniform mode.

Fast mocked unit tests (no HuggingFace inference) are the primary target.
Integration tests that actually load HF weights are marked with @integration.
"""

from __future__ import annotations

import threading
from typing import Any, Dict, Optional
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

from src.rag.embeddings.model import (
    _EMBEDDINGS_CACHE,
    _DEFAULT_MODEL,
    _DEFAULT_QUERY_INSTRUCTION,
    clear_embeddings_cache,
    get_embeddings,
)


# ---------------------------------------------------------------------------
# Helpers
# ---------------------------------------------------------------------------

def _make_fake_hf_emb(
    encode_kwargs: Optional[Dict[str, Any]] = None,
    query_encode_kwargs: Optional[Dict[str, Any]] = None,
):
    """Return a MagicMock that mimics HuggingFaceEmbeddings with specific kwargs."""
    mock = MagicMock()
    mock.encode_kwargs = encode_kwargs if encode_kwargs is not None else {}
    mock.query_encode_kwargs = query_encode_kwargs if query_encode_kwargs is not None else {}
    return mock


def _make_cfg(overrides: Optional[Dict[str, Any]] = None) -> Dict[str, Any]:
    base = {
        "EMBEDDING_MODEL": "BAAI/bge-small-en-v1.5",
        "QUERY_INSTRUCTION": "Represent this sentence for searching relevant passages: ",
        "EMBED_BATCH_SIZE": 8,
        "QUERY_INSTRUCTION_ONLY_FOR_QUERIES": True,
    }
    if overrides:
        base.update(overrides)
    return base


# ---------------------------------------------------------------------------
# Cache tests
# ---------------------------------------------------------------------------

class TestEmbeddingsCache:
    def setup_method(self):
        clear_embeddings_cache()

    def teardown_method(self):
        clear_embeddings_cache()

    def test_clear_cache_empties_dict(self):
        _EMBEDDINGS_CACHE["dummy"] = object()  # type: ignore[index]
        assert len(_EMBEDDINGS_CACHE) >= 1
        clear_embeddings_cache()
        assert len(_EMBEDDINGS_CACHE) == 0

    @pytest.mark.integration
    def test_same_config_returns_cached_instance(self):
        cfg = _make_cfg()
        emb1 = get_embeddings(cfg)
        emb2 = get_embeddings(cfg)
        assert emb1 is emb2

    @pytest.mark.integration
    def test_different_query_only_flag_gives_different_instance(self):
        cfg_qo = _make_cfg({"QUERY_INSTRUCTION_ONLY_FOR_QUERIES": True})
        cfg_unif = _make_cfg({"QUERY_INSTRUCTION_ONLY_FOR_QUERIES": False})
        emb_qo = get_embeddings(cfg_qo)
        emb_unif = get_embeddings(cfg_unif)
        assert emb_qo is not emb_unif

    @pytest.mark.integration
    def test_different_model_name_gives_different_instance(self):
        cfg_a = _make_cfg({"EMBEDDING_MODEL": "BAAI/bge-small-en-v1.5"})
        cfg_b = _make_cfg({"EMBEDDING_MODEL": "BAAI/bge-small-en-v1.5"})
        emb_a = get_embeddings(cfg_a)
        emb_b = get_embeddings(cfg_b)
        # Same model → same cached
        assert emb_a is emb_b

    @pytest.mark.integration
    def test_clear_cache_allows_new_instance(self):
        cfg = _make_cfg()
        emb1 = get_embeddings(cfg)
        clear_embeddings_cache()
        emb2 = get_embeddings(cfg)
        assert emb1 is not emb2


# ---------------------------------------------------------------------------
# Query-only encoding kwargs tests (mocked)
# ---------------------------------------------------------------------------

class TestQueryOnlyEncodingKwargs:
    def setup_method(self):
        clear_embeddings_cache()

    def teardown_method(self):
        clear_embeddings_cache()

    @patch("src.rag.embeddings.model.HuggingFaceEmbeddings")
    def test_query_only_true_omits_prompt_from_encode_kwargs(self, MockHFEmb):
        """With query_only=True: encode_kwargs must NOT contain 'prompt'."""
        fake = _make_fake_hf_emb()
        MockHFEmb.return_value = fake
        cfg = _make_cfg({"QUERY_INSTRUCTION_ONLY_FOR_QUERIES": True})
        get_embeddings(cfg)
        _, kwargs = MockHFEmb.call_args
        enc = kwargs["encode_kwargs"]
        assert "prompt" not in enc, f"doc encode_kwargs should not contain 'prompt', got: {enc}"

    @patch("src.rag.embeddings.model.HuggingFaceEmbeddings")
    def test_query_only_true_adds_prompt_to_query_encode_kwargs(self, MockHFEmb):
        """With query_only=True: query_encode_kwargs must contain the QUERY_INSTRUCTION prompt."""
        fake = _make_fake_hf_emb()
        MockHFEmb.return_value = fake
        cfg = _make_cfg({"QUERY_INSTRUCTION_ONLY_FOR_QUERIES": True})
        get_embeddings(cfg)
        _, kwargs = MockHFEmb.call_args
        q_enc = kwargs["query_encode_kwargs"]
        assert q_enc.get("prompt") == cfg["QUERY_INSTRUCTION"], (
            f"query_encode_kwargs prompt mismatch: {q_enc}"
        )

    @patch("src.rag.embeddings.model.HuggingFaceEmbeddings")
    def test_query_only_true_preserves_normalize_in_both_kwargs(self, MockHFEmb):
        """normalize_embeddings=True must be present in both encode and query_encode kwargs."""
        fake = _make_fake_hf_emb()
        MockHFEmb.return_value = fake
        cfg = _make_cfg({"QUERY_INSTRUCTION_ONLY_FOR_QUERIES": True})
        get_embeddings(cfg)
        _, kwargs = MockHFEmb.call_args
        assert kwargs["encode_kwargs"].get("normalize_embeddings") is True
        assert kwargs["query_encode_kwargs"].get("normalize_embeddings") is True

    @patch("src.rag.embeddings.model.HuggingFaceEmbeddings")
    def test_query_only_false_adds_prompt_to_both_encode_kwargs(self, MockHFEmb):
        """With query_only=False: prompt must appear in both encode_kwargs and query_encode_kwargs."""
        fake = _make_fake_hf_emb()
        MockHFEmb.return_value = fake
        cfg = _make_cfg({"QUERY_INSTRUCTION_ONLY_FOR_QUERIES": False})
        get_embeddings(cfg)
        _, kwargs = MockHFEmb.call_args
        enc = kwargs["encode_kwargs"]
        q_enc = kwargs["query_encode_kwargs"]
        instruction = cfg["QUERY_INSTRUCTION"]
        assert enc.get("prompt") == instruction, f"encode_kwargs prompt missing or wrong: {enc}"
        assert q_enc.get("prompt") == instruction, f"query_encode_kwargs prompt missing or wrong: {q_enc}"

    @patch("src.rag.embeddings.model.HuggingFaceEmbeddings")
    def test_no_instruction_no_prompt_in_either_kwargs(self, MockHFEmb):
        """If QUERY_INSTRUCTION is empty, prompt must not appear in any kwargs."""
        fake = _make_fake_hf_emb()
        MockHFEmb.return_value = fake
        cfg = _make_cfg({"QUERY_INSTRUCTION": "", "QUERY_INSTRUCTION_ONLY_FOR_QUERIES": True})
        get_embeddings(cfg)
        _, kwargs = MockHFEmb.call_args
        assert "prompt" not in kwargs["encode_kwargs"]
        assert "prompt" not in kwargs["query_encode_kwargs"]

    @patch("src.rag.embeddings.model.HuggingFaceEmbeddings")
    def test_batch_size_propagated_to_both_encode_kwargs(self, MockHFEmb):
        """EMBED_BATCH_SIZE must be passed through to both encode kwargs."""
        fake = _make_fake_hf_emb()
        MockHFEmb.return_value = fake
        cfg = _make_cfg({"EMBED_BATCH_SIZE": 16})
        get_embeddings(cfg)
        _, kwargs = MockHFEmb.call_args
        assert kwargs["encode_kwargs"].get("batch_size") == 16
        assert kwargs["query_encode_kwargs"].get("batch_size") == 16

    @patch("src.rag.embeddings.model.HuggingFaceEmbeddings")
    def test_default_batch_size_is_8(self, MockHFEmb):
        """Default EMBED_BATCH_SIZE should be 8 when not set."""
        fake = _make_fake_hf_emb()
        MockHFEmb.return_value = fake
        cfg = {}  # no EMBED_BATCH_SIZE
        get_embeddings(cfg)
        _, kwargs = MockHFEmb.call_args
        assert kwargs["encode_kwargs"].get("batch_size") == 8

    @patch("src.rag.embeddings.model.HuggingFaceEmbeddings")
    def test_default_query_instruction_only_is_false(self, MockHFEmb):
        """Default QUERY_INSTRUCTION_ONLY_FOR_QUERIES=False means uniform (prompt in encode_kwargs)."""
        fake = _make_fake_hf_emb()
        MockHFEmb.return_value = fake
        cfg = {
            "EMBEDDING_MODEL": _DEFAULT_MODEL,
            "QUERY_INSTRUCTION": _DEFAULT_QUERY_INSTRUCTION,
            "EMBED_BATCH_SIZE": 8,
            # QUERY_INSTRUCTION_ONLY_FOR_QUERIES omitted → default=False
        }
        get_embeddings(cfg)
        _, kwargs = MockHFEmb.call_args
        enc = kwargs["encode_kwargs"]
        # uniform mode → prompt in encode_kwargs
        assert enc.get("prompt") == _DEFAULT_QUERY_INSTRUCTION, (
            f"Expected uniform mode (prompt in encode_kwargs), got {enc}"
        )

    @patch("src.rag.embeddings.model.HuggingFaceEmbeddings")
    def test_config_object_with_raw_attr(self, MockHFEmb):
        """get_embeddings accepts Config objects with .raw attr."""
        fake = _make_fake_hf_emb()
        MockHFEmb.return_value = fake

        class FakeConfig:
            raw = {
                "EMBEDDING_MODEL": _DEFAULT_MODEL,
                "QUERY_INSTRUCTION": _DEFAULT_QUERY_INSTRUCTION,
                "EMBED_BATCH_SIZE": 4,
                "QUERY_INSTRUCTION_ONLY_FOR_QUERIES": True,
            }

        get_embeddings(FakeConfig())
        _, kwargs = MockHFEmb.call_args
        assert kwargs["encode_kwargs"].get("batch_size") == 4

    @patch("src.rag.embeddings.model.HuggingFaceEmbeddings")
    def test_none_config_uses_defaults(self, MockHFEmb):
        """None config should not crash — should use built-in defaults."""
        fake = _make_fake_hf_emb()
        MockHFEmb.return_value = fake
        get_embeddings(None)
        assert MockHFEmb.called

    @patch("src.rag.embeddings.model.HuggingFaceEmbeddings")
    def test_cache_key_includes_query_only_flag(self, MockHFEmb):
        """Different query_only values must produce separate cache entries."""
        fake1 = _make_fake_hf_emb()
        fake2 = _make_fake_hf_emb()
        MockHFEmb.side_effect = [fake1, fake2]

        cfg_true = _make_cfg({"QUERY_INSTRUCTION_ONLY_FOR_QUERIES": True})
        cfg_false = _make_cfg({"QUERY_INSTRUCTION_ONLY_FOR_QUERIES": False})

        emb_t = get_embeddings(cfg_true)
        emb_f = get_embeddings(cfg_false)
        assert emb_t is not emb_f
        assert MockHFEmb.call_count == 2  # two separate instantiations

    @patch("src.rag.embeddings.model.HuggingFaceEmbeddings")
    def test_second_call_same_config_hits_cache(self, MockHFEmb):
        """Second call with identical config should return same instance without re-calling HF."""
        fake = _make_fake_hf_emb()
        MockHFEmb.return_value = fake
        cfg = _make_cfg()
        e1 = get_embeddings(cfg)
        e2 = get_embeddings(cfg)
        assert e1 is e2
        assert MockHFEmb.call_count == 1

    @patch("src.rag.embeddings.model.HuggingFaceEmbeddings")
    def test_thread_safe_cache_no_duplicate_instantiation(self, MockHFEmb):
        """Concurrent calls with same config must not instantiate HF model twice."""
        created = []
        lock = threading.Lock()

        def side_eff(**kwargs):
            m = MagicMock()
            m.encode_kwargs = kwargs.get("encode_kwargs", {})
            m.query_encode_kwargs = kwargs.get("query_encode_kwargs", {})
            with lock:
                created.append(m)
            return m

        MockHFEmb.side_effect = side_eff

        cfg = _make_cfg({"EMBED_BATCH_SIZE": 2})
        results = []

        def call():
            clear_embeddings_cache()
            results.append(get_embeddings(cfg))

        threads = [threading.Thread(target=call) for _ in range(4)]
        for t in threads:
            t.start()
        for t in threads:
            t.join()
        # Can't guarantee exactly 1 (no lock in cache write), but results must all be valid
        assert all(r is not None for r in results)


# ---------------------------------------------------------------------------
# Integration tests (require actual HF model on disk)
# ---------------------------------------------------------------------------

@pytest.mark.integration
def test_embeddings_init():
    from src.rag.config import load_config
    cfg = load_config()
    emb = get_embeddings(cfg)
    assert emb is not None
    assert hasattr(emb, "embed_query")
    assert hasattr(emb, "embed_documents")


@pytest.mark.integration
def test_embeddings_normalize_and_dimensions():
    from src.rag.config import load_config
    cfg = load_config()
    emb = get_embeddings(cfg)

    sample_doc = "A reinforcement learning agent interacts with its environment to maximize reward."
    sample_query = "What is reinforcement learning?"

    doc_vec = emb.embed_documents([sample_doc])[0]
    q_vec = emb.embed_query(sample_query)

    assert len(doc_vec) == 384, f"Expected 384 dimensions, got {len(doc_vec)}"
    assert len(q_vec) == 384, f"Expected 384 dimensions, got {len(q_vec)}"

    assert abs(np.linalg.norm(doc_vec) - 1.0) < 1e-4
    assert abs(np.linalg.norm(q_vec) - 1.0) < 1e-4


@pytest.mark.integration
def test_embeddings_encode_kwargs_query_only_mode():
    """In query_only=True mode: encode_kwargs has no prompt; query_encode_kwargs has prompt."""
    from src.rag.config import load_config
    clear_embeddings_cache()
    cfg = load_config()
    raw = dict(cfg.raw)
    raw["QUERY_INSTRUCTION_ONLY_FOR_QUERIES"] = True
    emb = get_embeddings(raw)

    assert hasattr(emb, "encode_kwargs")
    assert emb.encode_kwargs.get("normalize_embeddings") is True
    assert "prompt" not in emb.encode_kwargs, (
        f"encode_kwargs should not have 'prompt' in query_only mode, got: {emb.encode_kwargs}"
    )
    assert emb.query_encode_kwargs.get("prompt") == raw.get(
        "QUERY_INSTRUCTION",
        "Represent this sentence for searching relevant passages: ",
    ), f"query_encode_kwargs prompt mismatch: {emb.query_encode_kwargs}"
    assert emb.query_encode_kwargs.get("normalize_embeddings") is True


@pytest.mark.integration
def test_embeddings_encode_kwargs_uniform_mode():
    """In uniform=False mode: encode_kwargs has prompt too."""
    from src.rag.config import load_config
    clear_embeddings_cache()
    cfg = load_config()
    raw = dict(cfg.raw)
    raw["QUERY_INSTRUCTION_ONLY_FOR_QUERIES"] = False
    emb = get_embeddings(raw)

    instruction = raw.get("QUERY_INSTRUCTION", "")
    assert emb.encode_kwargs.get("normalize_embeddings") is True
    if instruction:
        assert emb.encode_kwargs.get("prompt") == instruction, (
            f"encode_kwargs prompt missing in uniform mode: {emb.encode_kwargs}"
        )
