"""
test_retrieval.py — Validate production DenseRetriever, metadata filtering, and parent expansion.
"""

from unittest.mock import MagicMock, patch

from src.rag.chunking.parent_child import expand_to_parents
from src.rag.config import load_config
from src.rag.retrieval.dense import DenseRetriever


def test_dense_retriever_basic():
    config = load_config()
    retriever = DenseRetriever(config)

    query = "What is the Bellman equation for value functions?"
    results = retriever.retrieve(query, k=4)

    assert len(results) > 0, "Dense retriever must return non-empty results"
    assert len(results) <= 4, "Dense retriever must respect k limit"

    first_res = results[0]
    assert "parent_id" in first_res or "chunk_id" in first_res
    assert "text" in first_res
    assert len(first_res["text"]) > 0


def test_dense_retriever_candidate_ranking():
    config = load_config()
    retriever = DenseRetriever(config)

    candidates = retriever.retrieve_candidates("reinforcement learning problem", n=10)
    assert len(candidates) > 0
    assert len(candidates) <= 10

    # Verify scores are non-increasing
    scores = [c.get("score", 0.0) for c in candidates]
    for i in range(len(scores) - 1):
        assert scores[i] >= scores[i + 1] - 1e-5, "Candidate scores must be sorted descending"


def test_dense_retriever_metadata_filtering():
    config = load_config()
    retriever = DenseRetriever(config)

    # Filter to Chapter 3 (Finite Markov Decision Processes)
    results = retriever.retrieve("state and action values", k=3, chapter_no=3)
    assert len(results) > 0

    for r in results:
        meta = r.get("metadata", r)
        ch = meta.get("chapter_no")
        assert ch == 3, f"Expected chapter 3, got {ch}"


def test_parent_expansion_candidate_truncation_prevention():
    """Verify that a candidate child pool prevents premature truncation of valid parents."""
    parents_map = {
        f"p{i}": {"parent_id": f"p{i}", "text": f"Content of parent section {i}", "word_count": 50}
        for i in range(1, 10)
    }

    # Simulate 15 candidate children where first 4 contain duplicate parents (p1, p1, p2, p2)
    # and subsequent candidates (p3, p4) lie at ranks 5 and 6
    candidate_children = [
        {"chunk_id": "c1", "parent_id": "p1", "score": 0.95, "rank": 1},
        {"chunk_id": "c2", "parent_id": "p1", "score": 0.90, "rank": 2},
        {"chunk_id": "c3", "parent_id": "p2", "score": 0.85, "rank": 3},
        {"chunk_id": "c4", "parent_id": "p2", "score": 0.80, "rank": 4},
        {"chunk_id": "c5", "parent_id": "p3", "score": 0.75, "rank": 5},
        {"chunk_id": "c6", "parent_id": "p4", "score": 0.70, "rank": 6},
    ] + [
        {"chunk_id": f"c{i}", "parent_id": f"p{i}", "score": 0.5, "rank": i}
        for i in range(7, 16)
    ]

    # Without adequate candidate pool (slicing to top 4 before expansion), only p1 and p2 are discovered
    stifled = expand_to_parents(candidate_children[:4], parents_map, max_parents=4)
    assert len(stifled) == 2, "Truncated pool of 4 children should only find 2 unique parents"

    # With full candidate pool of 15 children, all 4 requested parents are discovered
    full = expand_to_parents(candidate_children, parents_map, max_parents=4)
    assert len(full) == 4, "Candidate pool of 15 children must yield 4 unique parents"
    assert [p["parent_id"] for p in full] == ["p1", "p2", "p3", "p4"]


def test_parent_expansion_duplicate_parents():
    """Verify that multiple child chunks referencing the same parent are deduplicated cleanly."""
    parents_map = {
        "p1": {"parent_id": "p1", "text": "Parent 1 text", "word_count": 30},
        "p2": {"parent_id": "p2", "text": "Parent 2 text", "word_count": 30},
    }

    children = [
        {"chunk_id": "c1", "parent_id": "p1", "rank": 1},
        {"chunk_id": "c2", "parent_id": "p1", "rank": 2},
        {"chunk_id": "c3", "parent_id": "p1", "rank": 3},
        {"chunk_id": "c4", "parent_id": "p2", "rank": 4},
    ]

    expanded = expand_to_parents(children, parents_map, max_parents=4)
    assert len(expanded) == 2
    assert [p["parent_id"] for p in expanded] == ["p1", "p2"]


def test_reranker_sliding_windows_cover_late_tail_and_respect_max_tokens():
    """Verify sliding windows score matches beyond 1800 chars and respect 512-token limit."""
    from src.rag.retrieval.hybrid import _split_reranker_windows

    long_prefix = "background discussion about reinforcement learning. " * 45  # ~2250 chars (> 1800)
    tail_answer = "The angular velocity of the first link ranges from -4pi to 4pi rad/s."
    text = long_prefix + tail_answer

    wins_no_tok = _split_reranker_windows("angular velocity first link", text, window_chars=1200, stride=600)
    assert len(wins_no_tok) >= 3
    assert any("-4pi to 4pi" in w for w in wins_no_tok)

    # Also test real MiniLM tokenizer bound (if cached/available via load_config retriever)
    cfg = load_config()
    ret = DenseRetriever(cfg)
    if getattr(ret, "_hybrid", None) and getattr(ret._hybrid, "reranker", None):
        tok = ret._hybrid.reranker.tokenizer
        math_dense_text = ("a_1 + b_2 * c_3 / d_4 " * 140).strip()
        bounded = _split_reranker_windows(
            "What is a_1?",
            math_dense_text,
            tokenizer=tok,
            window_chars=1200,
            stride=600,
            max_tokens=512,
        )
        assert len(bounded) >= 1
        for w in bounded:
            total_len = len(tok.encode("What is a_1?", w, add_special_tokens=True))
            assert total_len <= 512, f"Window exceeded 512 tokens: {total_len}"


def test_reranker_table_gating_protects_pure_figures(monkeypatch):
    """Verify RERANKER_INCLUDE_TABLES reranks table/top-5 table hits while skipping pure figure/label queries."""
    from types import SimpleNamespace
    from src.rag.retrieval.hybrid import HybridRetriever

    cfg = SimpleNamespace(raw={
        "PATHS": {"chunks": "nonexistent_chunks.jsonl", "parents": "nonexistent_parents.json", "chroma": "data/chroma_v2"},
        "RERANKER_ENABLED": False,
        "RERANKER_INCLUDE_TABLES": True,
        "RERANKER_WEIGHT": 0.5,
        "RERANKER_TOP_PARENTS": 10,
        "TOP_K": 4,
    })

    # Instantiate without touching live Chroma by stubbing minimal attributes
    ret = HybridRetriever.__new__(HybridRetriever)
    ret.cfg = cfg
    ret.bm25_weight = 1.0
    ret.dense_weight = 1.0
    ret.rrf_k = 60
    ret.label_boost = 0.05
    ret.reranker_weight = 0.5
    ret.rerank_top_parents = 10
    ret.reranker_include_tables = True
    ret.parents = {
        "p1": {"parent_id": "p1", "text": "Figure caption parent", "word_count": 20},
        "p2": {"parent_id": "p2", "text": "Contents table parent", "word_count": 20},
    }

    calls = []
    class FakeReranker:
        tokenizer = None
        def predict(self, pairs):
            calls.append(list(pairs))
            return [0.1] * len(pairs)

    ret.reranker = FakeReranker()
    ret._dense_candidates = lambda *a, **kw: []
    ret._bm25_candidates = lambda *a, **kw: []
    ret._label_matches = lambda *a, **kw: []
    ret._rerank_parents = lambda q, wp, fk, mw: (calls.append(("rerank", q)), wp[:fk])[1]

    # Case 1: top child is figure, rank 2 is table -> SHOULD rerank
    ret._rrf_fuse = lambda d, b, l: [
        {"chunk_id": "c1", "parent_id": "p1", "chunk_type": "figure", "score": 0.9},
        {"chunk_id": "c2", "parent_id": "p2", "chunk_type": "table", "score": 0.8},
    ]
    ret.retrieve("which sections cover TD learning")
    assert len(calls) == 1

    # Case 2: pure figure candidates only -> SHOULD NOT rerank
    calls.clear()
    ret._rrf_fuse = lambda d, b, l: [
        {"chunk_id": "c1", "parent_id": "p1", "chunk_type": "figure", "score": 0.9},
        {"chunk_id": "c2", "parent_id": "p2", "chunk_type": "figure", "score": 0.8},
    ]
    ret.retrieve("what does this diagram show")
    assert len(calls) == 0

    # Case 3: explicit label match present even with table -> SHOULD NOT rerank
    calls.clear()
    ret._label_matches = lambda *a, **kw: [{"chunk_id": "c2", "parent_id": "p2", "chunk_type": "table"}]
    ret._rrf_fuse = lambda d, b, l: [
        {"chunk_id": "c2", "parent_id": "p2", "chunk_type": "table", "score": 0.9},
        {"chunk_id": "c1", "parent_id": "p1", "chunk_type": "figure", "score": 0.8},
    ]
    ret.retrieve("What is in Table 2.1?")
    assert len(calls) == 0


def test_bm25_math_symbol_tokenization():
    """Verify BM25_ALLOW_MATH_SYMBOLS keeps 1-char & Greek symbols while blocking stopwords."""
    from src.rag.retrieval.hybrid import tokenize_bm25

    sample = "A vector e decays by γλ and ϵ-greedy updates q(s, a) in Section 12.1."
    legacy = tokenize_bm25(sample, allow_math_symbols=False)
    assert "e" not in legacy
    assert "q" not in legacy

    math_toks = tokenize_bm25(sample, allow_math_symbols=True)
    for expected in ("vector", "e", "γλ", "ε-greedy", "q", "s", "12.1"):
        assert expected in math_toks, f"Expected {expected!r} in {math_toks}"
    for stop in ("a", "in"):
        assert stop not in math_toks, f"Stopword {stop!r} leaked into {math_toks}"


def test_narrative_example_and_section_boost_keeps_reranker_active():
    """Verify Example X.Y / Section X.Y boosting prefers body chunks and keeps CrossEncoder reranking enabled."""
    from types import SimpleNamespace
    from src.rag.retrieval.hybrid import HybridRetriever, _extract_narrative_refs

    ex_refs, sec_refs = _extract_narrative_refs(
        "Compare Section 14.3, Section 14.4, and Section 14.6 with Gambler's Problem (Example 4.3)."
    )
    assert ex_refs == {"4.3"}
    assert sec_refs == {"14.3", "14.4", "14.6"}

    ret = HybridRetriever.__new__(HybridRetriever)
    ret.cfg = SimpleNamespace(raw={"TOP_K": 5, "CANDIDATE_POOL_SIZE": 40, "MAX_CONTEXT_WORDS": 3400})
    ret.bm25_weight = 1.0
    ret.dense_weight = 1.0
    ret.rrf_k = 60
    ret.label_boost = 0.05
    ret.section_example_boost = 0.03
    ret.reranker_weight = 0.5
    ret.rerank_top_parents = 10
    ret.reranker_include_tables = True
    ret.bm25_chunks = [
        {"chunk_id": "c_tail", "parent_id": "p_tail", "chunk_type": "text", "text": "Value iteration sweep ends. Example 4.3: Gambler's Problem"},
        {
            "chunk_id": "c_body",
            "parent_id": "p_body",
            "chunk_type": "text",
            "text": (
                "Example 4.3: Gambler's Problem A gambler makes bets on the outcomes of a sequence of coin flips. "
                "The state is the gambler's capital s in {1, ..., 99} and actions are stakes in {0, ..., min(s, 100 - s)}."
            ),
        },
        {
            "chunk_id": "c_14_3",
            "parent_id": "p_14_3",
            "chunk_type": "text",
            "section_no": "14.3",
            "section_title": "14.3 Acrobot",
            "text": "Acrobot uses tile coding with 48 tilings and Sarsa(lambda).",
        },
    ]
    ex_hits = ret._narrative_label_matches("What are states in Example 4.3?")
    assert [h["chunk_id"] for h in ex_hits] == ["c_body"]

    sec_hits = ret._narrative_label_matches("What algorithm is in Section 14.3?")
    assert [h["chunk_id"] for h in sec_hits] == ["c_14_3"]

    # Confirm retrieve() calls _rerank_parents even when narrative_cands matched
    ret.parents = {
        "p_body": {"parent_id": "p_body", "text": ret.bm25_chunks[1]["text"], "word_count": 35},
        "p_14_3": {"parent_id": "p_14_3", "text": ret.bm25_chunks[2]["text"], "word_count": 12},
    }
    rerank_called = []

    class DummyReranker:
        tokenizer = None

    ret.reranker = DummyReranker()
    ret._dense_candidates = lambda *a, **kw: [{"chunk_id": "c_14_3", "parent_id": "p_14_3", "chunk_type": "text"}]
    ret._bm25_candidates = lambda *a, **kw: [{"chunk_id": "c_body", "parent_id": "p_body", "chunk_type": "text"}]
    ret._label_matches = lambda *a, **kw: []
    ret._rerank_parents = lambda q, wp, fk, mw: (rerank_called.append(True), wp[:fk])[1]
    res = ret.retrieve("Explain Example 4.3 and Section 14.3", k=5)
    assert rerank_called == [True]
    assert {p["parent_id"] for p in res} == {"p_body", "p_14_3"}


def test_hybrid_retrieve_scores_ce_on_suspicious_figure_led_query():
    """Verify figure-led candidates with low coverage or dense score trigger reranking when gate enabled."""
    from types import SimpleNamespace
    from src.rag.retrieval.hybrid import HybridRetriever

    cfg = SimpleNamespace(raw={
        "PATHS": {"chunks": "data/chunks.jsonl", "parents": "data/parents.json", "chroma": "data/chroma_v2"},
        "TOP_K": 5,
        "CANDIDATE_POOL_SIZE": 40,
        "MAX_CONTEXT_WORDS": 3400,
        "RERANKER_ENABLED": True,
        "RERANKER_WEIGHT": 0.5,
        "RERANKER_TOP_PARENTS": 10,
        "RERANKER_INCLUDE_TABLES": True,
        "ABSTENTION_GATE_ENABLED": True,
    })

    ret = HybridRetriever.__new__(HybridRetriever)
    ret.cfg = cfg
    ret.bm25_weight = 1.0
    ret.dense_weight = 1.0
    ret.rrf_k = 60
    ret.label_boost = 0.05
    ret.section_example_boost = 0.03
    ret.reranker_weight = 0.5
    ret.rerank_top_parents = 10
    ret.reranker_include_tables = True
    ret.bm25_allow_math_symbols = False
    ret._bm25_df = {"quantum": 2, "circuits": 3}
    ret._bm25_num_docs = 100

    ret.parents = {
        "p_fig": {
            "parent_id": "p_fig",
            "text": "Figure showing state-action network diagram.",
            "word_count": 20,
        }
    }

    calls = []

    class MockReranker:
        tokenizer = None

        def predict(self, pairs):
            calls.append(pairs)
            return [-6.25] * len(pairs)

    ret.reranker = MockReranker()
    ret._dense_candidates = lambda *a, **kw: [
        {"chunk_id": "c_fig", "parent_id": "p_fig", "chunk_type": "figure", "score": 0.55, "dense_score": 0.55}
    ]
    ret._bm25_candidates = lambda *a, **kw: []
    ret._label_matches = lambda *a, **kw: []
    ret._narrative_label_matches = lambda *a, **kw: []

    results = ret.retrieve("How do quantum circuits implement Q-learning?")
    assert len(calls) == 1, "Reranker must be invoked on suspicious figure-led query under ABSTENTION_GATE_ENABLED"
    assert len(results) == 1
    assert "retrieval_confidence" in results[0]
    assert results[0]["retrieval_confidence"]["reranked"] is True
    assert results[0]["retrieval_confidence"]["max_ce"] == -6.25
    assert results[0]["retrieval_confidence"]["top1_dense"] == 0.55


def test_dense_retriever_shares_preloaded_resources_with_hybrid():
    """Verify DenseRetriever shares chunks, parents, and vector_store with HybridRetriever (Step 10 dedup)."""
    from unittest.mock import MagicMock
    from src.rag.retrieval.dense import DenseRetriever

    mock_cfg = {
        "PATHS": {"chunks": "data/chunks.jsonl", "parents": "data/parents.json", "chroma": "data/chroma_v2"},
        "RETRIEVAL_MODE": "hybrid",
        "TOP_K": 5,
    }
    dummy_emb = MagicMock()

    with patch("src.rag.retrieval.dense.VectorStore") as mock_vs_cls:
        mock_vs = MagicMock()
        mock_vs_cls.return_value = mock_vs

        ret = DenseRetriever(config=mock_cfg, embeddings=dummy_emb, mode="hybrid")
        assert ret._hybrid is not None
        assert ret._hybrid.chunks is ret.chunks
        assert ret._hybrid.chunk_map is ret.chunk_map
        assert ret._hybrid.parents is ret.parents
        assert ret._hybrid.vector_store is ret.vector_store


def test_dense_retriever_dense_mode_attaches_retrieval_confidence():
    """Verify DenseRetriever in pure dense mode attaches retrieval_confidence to parents."""
    from unittest.mock import MagicMock
    from src.rag.retrieval.dense import DenseRetriever

    mock_cfg = {
        "PATHS": {"chunks": "data/chunks.jsonl", "parents": "data/parents.json", "chroma": "data/chroma_v2"},
        "RETRIEVAL_MODE": "dense",
        "TOP_K": 2,
    }
    dummy_emb = MagicMock()

    with patch("src.rag.retrieval.dense.VectorStore") as mock_vs_cls:
        mock_vs = MagicMock()
        mock_vs_cls.return_value = mock_vs

        ret = DenseRetriever(config=mock_cfg, embeddings=dummy_emb, mode="dense")
        ret.parents = {
            "p1": {"parent_id": "p1", "text": "Temporal difference learning updates.", "word_count": 10}
        }
        ret.retrieve_candidates = MagicMock(return_value=[
            {"chunk_id": "c1", "parent_id": "p1", "score": 0.78, "rank": 1}
        ])

        results = ret.retrieve("temporal difference", mode="dense")
        assert len(results) == 1
        conf = results[0].get("retrieval_confidence")
        assert conf is not None
        assert conf["top1_dense"] == 0.78
        assert conf["max_ce"] is None
        assert conf["reranked"] is False
        assert conf["has_labels"] is False
        assert 0.0 <= conf["cov_idf_top5"] <= 1.0


def test_hybrid_retriever_page_filtering_max_page_no_enforced():
    """Verify _matches_filters enforces both min_page_no and max_page_no correctly."""
    from src.rag.retrieval.hybrid import HybridRetriever

    chunk = {
        "chunk_id": "c1",
        "chapter_no": 3,
        "min_page_no": 50,
        "max_page_no": 55,
    }

    # Within bounds -> matches
    assert HybridRetriever._matches_filters(chunk, chapter_no=3, page_no=50) is True
    assert HybridRetriever._matches_filters(chunk, chapter_no=3, page_no=53) is True
    assert HybridRetriever._matches_filters(chunk, chapter_no=3, page_no=55) is True

    # Below min_page_no -> rejected
    assert HybridRetriever._matches_filters(chunk, chapter_no=3, page_no=49) is False

    # Above max_page_no -> rejected
    assert HybridRetriever._matches_filters(chunk, chapter_no=3, page_no=56) is False

    # Chapter mismatch -> rejected
    assert HybridRetriever._matches_filters(chunk, chapter_no=4, page_no=52) is False


def test_compute_cov_idf_with_bm25_df():
    """Verify compute_cov_idf weights rare query tokens more heavily than frequent tokens."""
    from src.rag.generation.abstention import compute_cov_idf

    df = {"rare": 1, "common": 90}
    num_docs = 100

    # Passage contains only 'rare'
    parents_rare = [{"text": "This passage has the rare concept."}]
    cov_rare = compute_cov_idf("rare common", parents_rare, df=df, num_docs=num_docs)

    # Passage contains only 'common'
    parents_common = [{"text": "This passage has the common concept."}]
    cov_common = compute_cov_idf("rare common", parents_common, df=df, num_docs=num_docs)

    assert cov_rare > cov_common, f"Rare token coverage ({cov_rare}) should exceed common token coverage ({cov_common})"
    assert 0.0 < cov_common < cov_rare < 1.0


def test_hybrid_retrieve_post_rerank_cov_idf_reflects_promoted_parents():
    """Verify post-rerank cov_idf_top5 reflects parents promoted into final_parents[:5]."""
    from types import SimpleNamespace
    from src.rag.retrieval.hybrid import HybridRetriever

    cfg = SimpleNamespace(raw={
        "TOP_K": 1,
        "CANDIDATE_POOL_SIZE": 10,
        "MAX_CONTEXT_WORDS": 3400,
        "RERANKER_ENABLED": True,
        "RERANKER_WEIGHT": 2.0,
        "RERANKER_TOP_PARENTS": 5,
        "RERANKER_INCLUDE_TABLES": True,
    })

    ret = HybridRetriever.__new__(HybridRetriever)
    ret.cfg = cfg
    ret.bm25_weight = 1.0
    ret.dense_weight = 1.0
    ret.rrf_k = 60
    ret.label_boost = 0.0
    ret.section_example_boost = 0.0
    ret.reranker_weight = 2.0
    ret.rerank_top_parents = 5
    ret.reranker_include_tables = True
    ret.bm25_allow_math_symbols = False
    ret._bm25_df = {"bellman": 5, "optimality": 5}
    ret._bm25_num_docs = 100

    ret.parents = {
        "p_irrelevant": {"parent_id": "p_irrelevant", "text": "Unrelated topic overview.", "word_count": 10},
        "p_relevant": {"parent_id": "p_relevant", "text": "Bellman optimality equations.", "word_count": 10},
    }

    # fused child order: p_irrelevant first, p_relevant second
    ret._dense_candidates = lambda *a, **kw: [
        {"chunk_id": "c1", "parent_id": "p_irrelevant", "chunk_type": "text", "score": 0.8},
        {"chunk_id": "c2", "parent_id": "p_relevant", "chunk_type": "text", "score": 0.5},
    ]
    ret._bm25_candidates = lambda *a, **kw: []
    ret._label_matches = lambda *a, **kw: []
    ret._narrative_label_matches = lambda *a, **kw: []

    class MockReranker:
        tokenizer = None

        def predict(self, pairs):
            scores = []
            for _, doc in pairs:
                if "Bellman" in doc:
                    scores.append(5.2)
                else:
                    scores.append(-4.1)
            return scores

    ret.reranker = MockReranker()

    results = ret.retrieve("bellman optimality", k=1)
    assert len(results) == 1
    assert results[0]["parent_id"] == "p_relevant"
    conf = results[0]["retrieval_confidence"]
    assert conf["reranked"] is True
    assert conf["max_ce"] == 5.2
    assert conf["cov_idf_top5"] == 1.0, "cov_idf_top5 must reflect promoted p_relevant in final_parents[:5]"


def test_hybrid_retrieve_filters_non_finite_ce_scores():
    """Verify non-finite -inf CE scores do not become max_ce."""
    from types import SimpleNamespace
    from src.rag.retrieval.hybrid import HybridRetriever

    cfg = SimpleNamespace(raw={
        "TOP_K": 1,
        "CANDIDATE_POOL_SIZE": 10,
        "MAX_CONTEXT_WORDS": 3400,
        "RERANKER_ENABLED": True,
        "RERANKER_WEIGHT": 0.5,
        "RERANKER_TOP_PARENTS": 5,
        "RERANKER_INCLUDE_TABLES": True,
    })

    ret = HybridRetriever.__new__(HybridRetriever)
    ret.cfg = cfg
    ret.bm25_weight = 1.0
    ret.dense_weight = 1.0
    ret.rrf_k = 60
    ret.label_boost = 0.0
    ret.section_example_boost = 0.0
    ret.reranker_weight = 0.5
    ret.rerank_top_parents = 5
    ret.reranker_include_tables = True
    ret.bm25_allow_math_symbols = False
    ret._bm25_df = {}
    ret._bm25_num_docs = 10

    ret.parents = {
        "p1": {"parent_id": "p1", "text": "Sample text.", "word_count": 10},
    }
    ret._dense_candidates = lambda *a, **kw: [{"chunk_id": "c1", "parent_id": "p1", "chunk_type": "text", "score": 0.7}]
    ret._bm25_candidates = lambda *a, **kw: []
    ret._label_matches = lambda *a, **kw: []
    ret._narrative_label_matches = lambda *a, **kw: []

    class MockReranker:
        tokenizer = None

        def predict(self, pairs):
            return [float("-inf")] * len(pairs)

    ret.reranker = MockReranker()
    results = ret.retrieve("sample", k=1)
    assert len(results) == 1
    assert results[0]["retrieval_confidence"]["max_ce"] is None


