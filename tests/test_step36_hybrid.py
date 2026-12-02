"""
tests/test_step36_hybrid.py — Focused unit tests for Step 3 & Step 6 upgrades in HybridRetriever.

Runs standalone without Ollama, live ChromaDB data, or step36-prep's decompose.py file.
"""

from types import SimpleNamespace
from unittest.mock import patch

from src.rag.retrieval import hybrid as hybrid_mod
from src.rag.retrieval.hybrid import HybridRetriever, _split_reranker_windows


def _make_stub_retriever(cfg_raw=None, parents=None, chunk_map=None, bm25_chunks=None):
    """Build a HybridRetriever without touching disk/Chroma/sentence-transformers."""
    ret = HybridRetriever.__new__(HybridRetriever)
    raw = dict(cfg_raw or {})
    ret.cfg = SimpleNamespace(raw=raw)
    ret.k = int(raw.get("TOP_K", 5))
    ret.bm25_weight = float(raw.get("BM25_WEIGHT", 1.0))
    ret.dense_weight = float(raw.get("DENSE_WEIGHT", 1.0))
    ret.rrf_k = int(raw.get("RRF_K", 60))
    ret.label_boost = float(raw.get("LABEL_MATCH_BOOST", 0.05))
    ret.section_example_boost = float(raw.get("SECTION_EXAMPLE_BOOST", 0.03))
    ret.reranker_weight = float(raw.get("RERANKER_WEIGHT", 0.5))
    ret.reranker_ce_rrf_k = int(raw.get("RERANKER_CE_RRF_K", 60))
    ret.rerank_top_parents = int(raw.get("RERANKER_TOP_PARENTS", 10))
    ret.reranker_window_chars = int(raw.get("RERANKER_WINDOW_CHARS", 1600))
    ret.reranker_window_stride = int(raw.get("RERANKER_WINDOW_STRIDE", 1200))
    ret.reranker_max_windows = int(raw.get("RERANKER_MAX_WINDOWS_PER_PARENT", 2))
    ret.reranker_window_top_candidates = int(raw.get("RERANKER_WINDOW_TOP_CANDIDATES", 5))
    ret.reranker_max_length = int(raw.get("RERANKER_MAX_LENGTH", 512))
    ret.reranker_include_tables = bool(raw.get("RERANKER_INCLUDE_TABLES", True))
    ret.query_decomposition_enabled = bool(raw.get("QUERY_DECOMPOSITION_ENABLED", False))
    ret.query_decomposition_max_subqueries = int(raw.get("QUERY_DECOMPOSITION_MAX_SUBQUERIES", 3))
    ret.bm25_allow_math_symbols = bool(raw.get("BM25_ALLOW_MATH_SYMBOLS", False))
    ret.parents = parents or {}
    ret.chunk_map = chunk_map or {}
    ret.bm25_chunks = bm25_chunks or []
    ret._bm25_df = {}
    ret._bm25_num_docs = 100
    ret.reranker = None
    return ret


def test_reranker_ce_rrf_k_promotes_lower_rank_candidates():
    """Verify RERANKER_CE_RRF_K=15 + RERANKER_WEIGHT=0.7 lets top-CE candidates at ranks 2-10 climb cleanly."""
    parents = [
        {"parent_id": f"p{i}", "text": f"Passage {i} text", "word_count": 20}
        for i in range(1, 10)
    ]

    class Rank8WinsReranker:
        tokenizer = None

        def predict(self, pairs):
            # p8 gets highest CE score (#1); p1 gets CE rank 2 (above p2..p7)
            scores = []
            for _, doc in pairs:
                if "Passage 8" in doc:
                    scores.append(6.5)
                elif "Passage 1" in doc:
                    scores.append(1.5)
                else:
                    scores.append(1.0)
            return scores

    # Step 4 default (ce_rrf_k=60, w=0.5): rank 8 with CE=#1 stays behind rank 1
    ret_step4 = _make_stub_retriever(cfg_raw={"RERANKER_WEIGHT": 0.5})
    assert ret_step4.reranker_ce_rrf_k == 60
    ret_step4.reranker = Rank8WinsReranker()
    out_step4 = ret_step4._rerank_parents("query", [dict(p) for p in parents], max_parents=3, max_words=500)
    assert out_step4[0]["parent_id"] == "p1"

    # Step 3 calibrated fusion (ce_rrf_k=15, w=0.7): rank 8 with CE=#1 climbs to #1
    ret_step3 = _make_stub_retriever(cfg_raw={"RERANKER_WEIGHT": 0.7, "RERANKER_CE_RRF_K": 15})
    assert ret_step3.reranker_ce_rrf_k == 15
    ret_step3.reranker = Rank8WinsReranker()
    out_step3 = ret_step3._rerank_parents("query", [dict(p) for p in parents], max_parents=3, max_words=500)
    assert out_step3[0]["parent_id"] == "p8"
    assert out_step3[0]["ce_score"] == 6.5


def test_child_anchored_window_scores_tail_even_past_top_candidates():
    """Verify child-anchored windows reach char 4665 tails even for ranks > WINDOW_TOP_CANDIDATES."""
    filler = ("Reinforcement learning background theory and examples. " * 90)  # ~4680 chars
    tail_chunk = "MENACE uses matchboxes with colored beads to learn noughts and crosses."
    full_text = filler[:4655] + " " + tail_chunk  # > 4700 chars

    # Direct helper test with max_windows=1 (simulating rank 7 candidate)
    wins = _split_reranker_windows(
        "What is MENACE?",
        full_text,
        tokenizer=None,
        window_chars=1600,
        stride=1400,
        anchor_text=tail_chunk,
        max_windows=1,
    )
    assert len(wins) == 1
    assert "MENACE" in wins[0]

    # End-to-end _rerank_parents: rank 7 parent uses chunk_map[source_child_id] as anchor
    parents = [
        {"parent_id": f"p{i}", "text": f"Generic intro {i} " * 40, "word_count": 60}
        for i in range(1, 7)
    ]
    parents.append({
        "parent_id": "p_tail",
        "text": full_text,
        "word_count": 700,
        "source_child_id": "c_tail",
    })
    chunk_map = {"c_tail": {"chunk_id": "c_tail", "text": tail_chunk}}

    seen_pairs = []

    class TailCheckingReranker:
        tokenizer = None

        def predict(self, pairs):
            seen_pairs.extend(pairs)
            return [8.0 if "MENACE" in doc else -1.0 for _, doc in pairs]

    ret = _make_stub_retriever(
        cfg_raw={
            "RERANKER_WEIGHT": 0.7,
            "RERANKER_CE_RRF_K": 15,
            "RERANKER_WINDOW_CHARS": 1600,
            "RERANKER_WINDOW_STRIDE": 1400,
            "RERANKER_MAX_WINDOWS_PER_PARENT": 3,
            "RERANKER_WINDOW_TOP_CANDIDATES": 5,
        },
        chunk_map=chunk_map,
    )
    ret.reranker = TailCheckingReranker()

    reranked = ret._rerank_parents("What is MENACE?", parents, max_parents=3, max_words=3400)
    assert reranked[0]["parent_id"] == "p_tail"
    assert reranked[0]["ce_score"] == 8.0
    assert any("MENACE" in doc for _, doc in seen_pairs)


def test_split_reranker_windows_one_shot_slice_encodes_query_once():
    """Verify query is encoded once outside the loop and long windows slice in one shot <= max_tokens."""
    class SpyTokenizer:
        def __init__(self):
            self.encode_calls = []

        def encode(self, text, text_pair=None, add_special_tokens=False):
            self.encode_calls.append((text, text_pair, add_special_tokens))
            if text_pair is not None:
                return text.split() + text_pair.split() + (["[CLS]", "[SEP]", "[SEP]"] if add_special_tokens else [])
            return text.split()

        def decode(self, ids, skip_special_tokens=True):
            return " ".join(ids)

    tok = SpyTokenizer()
    query = "temporal difference learning value update"
    long_doc = " ".join(f"tok{i}" for i in range(600))  # > doc_budget tokens

    wins = _split_reranker_windows(
        query,
        long_doc,
        tokenizer=tok,
        window_chars=1500,
        stride=1200,
        max_tokens=128,
        max_windows=3,
    )
    assert 1 <= len(wins) <= 3
    query_encodes = [c for c in tok.encode_calls if c[0] == query]
    assert len(query_encodes) == 1, f"Expected query to be encoded once, got {len(query_encodes)}"
    assert all(c[1] is None for c in tok.encode_calls), "Expected no pair re-encode polling loop"
    for w in wins:
        assert len(w.split()) + len(query.split()) + 3 <= 128


def test_narrative_label_matches_prioritizes_def_headers_and_starred_sections():
    """Verify **Example headers beat Exercise cross-mentions and Unicode ∗ section headers match."""
    bm25_chunks = [
        {
            "chunk_id": "c_ex_ref",
            "parent_id": "p_ex_ref",
            "chunk_type": "text",
            "text": (
                "**Exercise 6.11** Describe how the task of Jack's Car Rental (Example 4.2) could be "
                "reformulated in terms of afterstates and why such a reformulation speeds convergence."
            ),
        },
        {
            "chunk_id": "c_ex_def",
            "parent_id": "p_ex_def",
            "chunk_type": "text",
            "text": (
                "Policy iteration converges fast. **Example 4.2: Jack's Car Rental** "
                "Jack manages two locations for a nationwide car rental company where customers arrive daily."
            ),
        },
        {
            "chunk_id": "c_star_35",
            "parent_id": "p_star_35",
            "chunk_type": "text",
            "section_no": "",
            "section_title": "_∗_ **3.5 The Markov Property**",
            "text": "The state signal must retain all relevant information about the past.",
        },
        {
            "chunk_id": "c_star_58",
            "parent_id": "p_star_58",
            "chunk_type": "text",
            "section_no": "",
            "section_title": "_∗_ **5.8 Importance Sampling on Truncated Returns**",
            "text": "Truncated returns reduce variance in off-policy evaluation.",
        },
    ]
    ret = _make_stub_retriever(bm25_chunks=bm25_chunks)

    ex_hits = ret._narrative_label_matches("Explain Example 4.2")
    assert [c["chunk_id"] for c in ex_hits] == ["c_ex_def"]

    sec_hits = ret._narrative_label_matches("Compare Section 3.5 and Section 5.8")
    assert {c["chunk_id"] for c in sec_hits} == {"c_star_35", "c_star_58"}


def test_should_rerank_pins_partial_label_cands_and_respects_full_label_queries():
    """Verify partial-label queries pin matched label parents while reranking prose tail."""
    parents = {
        "p_fig": {"parent_id": "p_fig", "text": "Figure 3.1 diagram of MDP loop.", "word_count": 20},
        "p_noise1": {"parent_id": "p_noise1", "text": "Historical notes on trial and error.", "word_count": 20},
        "p_noise2": {"parent_id": "p_noise2", "text": "Exercises on tic-tac-toe.", "word_count": 20},
        "p_bellman": {"parent_id": "p_bellman", "text": "Bellman optimality equation defines optimal value.", "word_count": 20},
    }
    ret = _make_stub_retriever(
        cfg_raw={"TOP_K": 3, "RERANKER_WEIGHT": 0.7, "RERANKER_CE_RRF_K": 15},
        parents=parents,
    )

    predict_calls = []

    class TailReranker:
        tokenizer = None

        def predict(self, pairs):
            predict_calls.append(pairs)
            return [7.0 if "Bellman optimality" in doc else -1.0 for _, doc in pairs]

    ret.reranker = TailReranker()
    ret._dense_candidates = lambda *a, **kw: [
        {"chunk_id": "c_fig", "parent_id": "p_fig", "chunk_type": "figure", "score": 0.9},
        {"chunk_id": "c_n1", "parent_id": "p_noise1", "chunk_type": "text", "score": 0.8},
        {"chunk_id": "c_n2", "parent_id": "p_noise2", "chunk_type": "text", "score": 0.75},
        {"chunk_id": "c_bell", "parent_id": "p_bellman", "chunk_type": "text", "score": 0.6},
    ]
    ret._bm25_candidates = lambda *a, **kw: []
    ret._label_matches = lambda *a, **kw: [{"chunk_id": "c_fig", "parent_id": "p_fig", "chunk_type": "figure"}]
    ret._narrative_label_matches = lambda *a, **kw: []

    # Partial-label + prose query: p_fig stays pinned at #1, tail reranks p_bellman to #2
    res_mixed = ret.retrieve("Explain Figure 3.1 and Bellman optimality equation", k=3)
    assert len(predict_calls) == 1
    assert [p["parent_id"] for p in res_mixed] == ["p_fig", "p_bellman", "p_noise1"]
    assert res_mixed[0]["retrieval_confidence"]["has_labels"] is True
    assert res_mixed[0]["retrieval_confidence"]["reranked"] is True
    assert res_mixed[0]["retrieval_confidence"]["max_ce"] == 7.0

    # Explicit full-label query: skips CrossEncoder even when prose parents exist in tail
    predict_calls.clear()
    res_pure = ret.retrieve("Describe Figure 3.1", k=3)
    assert len(predict_calls) == 0
    assert res_pure[0]["parent_id"] == "p_fig"
    assert res_pure[0]["retrieval_confidence"]["has_labels"] is True
    assert res_pure[0]["retrieval_confidence"]["reranked"] is False


def test_step6_query_decomposition_fuses_subqueries_and_scores_against_full_query(monkeypatch):
    """Verify QUERY_DECOMPOSITION_ENABLED fuses sub-query child pools while CE & cov_idf use full query."""
    parents = {
        "p_overview": {"parent_id": "p_overview", "text": "Overview comparing general topics.", "word_count": 20},
        "p_sarsa": {"parent_id": "p_sarsa", "text": "Sarsa is an on-policy TD control algorithm.", "word_count": 20},
        "p_qlearn": {"parent_id": "p_qlearn", "text": "Q-learning is an off-policy TD control algorithm.", "word_count": 20},
        "p_other": {"parent_id": "p_other", "text": "Dynamic programming sweeps.", "word_count": 20},
    }
    ret = _make_stub_retriever(
        cfg_raw={
            "TOP_K": 3,
            "RERANKER_WEIGHT": 0.7,
            "RERANKER_CE_RRF_K": 15,
            "RERANKER_TOP_PARENTS": 3,
            "QUERY_DECOMPOSITION_ENABLED": True,
        },
        parents=parents,
    )
    ret._bm25_df = {"compare": 10, "sarsa": 2, "q-learning": 2}
    ret._bm25_num_docs = 100

    seen_dense_queries = []
    seen_bm25_queries = []

    def fake_dense(q, n=40, filters=None):
        seen_dense_queries.append(q)
        if q == "Sarsa":
            return [{"chunk_id": "c_sarsa", "parent_id": "p_sarsa", "chunk_type": "text", "score": 0.9}]
        if q == "Q-learning":
            return [{"chunk_id": "c_qlearn", "parent_id": "p_qlearn", "chunk_type": "text", "score": 0.9}]
        # Full query alone misses p_qlearn in top 3
        return [
            {"chunk_id": "c_ov", "parent_id": "p_overview", "chunk_type": "text", "score": 0.72},
            {"chunk_id": "c_other", "parent_id": "p_other", "chunk_type": "text", "score": 0.70},
            {"chunk_id": "c_sarsa", "parent_id": "p_sarsa", "chunk_type": "text", "score": 0.65},
        ]

    def fake_bm25(q, n=40, chapter_no=None, page_no=None):
        seen_bm25_queries.append(q)
        if q == "Sarsa":
            return [{"chunk_id": "c_sarsa", "parent_id": "p_sarsa", "chunk_type": "text", "score": 12.0}]
        if q == "Q-learning":
            return [{"chunk_id": "c_qlearn", "parent_id": "p_qlearn", "chunk_type": "text", "score": 12.0}]
        return [
            {"chunk_id": "c_ov", "parent_id": "p_overview", "chunk_type": "text", "score": 5.0},
            {"chunk_id": "c_other", "parent_id": "p_other", "chunk_type": "text", "score": 4.0},
        ]

    ce_queries = []

    class FullQueryCheckingReranker:
        tokenizer = None

        def predict(self, pairs):
            ce_queries.extend(q for q, _ in pairs)
            return [3.0 if ("Sarsa" in d or "Q-learning" in d) else 0.1 for _, d in pairs]

    ret.reranker = FullQueryCheckingReranker()
    ret._dense_candidates = fake_dense
    ret._bm25_candidates = fake_bm25
    ret._label_matches = lambda *a, **kw: []
    ret._narrative_label_matches = lambda *a, **kw: []

    full_query = "Compare Sarsa and Q-learning"
    monkeypatch.setattr(
        hybrid_mod,
        "decompose_query",
        lambda q, max_subqueries=3: ["Sarsa", "Q-learning"] if "Compare" in q else [q],
    )

    res = ret.retrieve(full_query, k=3)
    assert seen_dense_queries == [full_query, "Sarsa", "Q-learning"]
    assert seen_bm25_queries == [full_query, "Sarsa", "Q-learning"]
    assert {p["parent_id"] for p in res[:2]} == {"p_sarsa", "p_qlearn"}
    assert ce_queries and all(q == full_query for q in ce_queries)
    conf = res[0]["retrieval_confidence"]
    assert conf["top1_dense"] == 0.72
    assert conf["top1_bm25"] == 5.0
    assert conf["cov_idf_top5"] > 0.7

    # Single-topic query: no extra sub-query retrieval
    seen_dense_queries.clear()
    seen_bm25_queries.clear()
    ret.retrieve("What is Sarsa?", k=3)
    assert seen_dense_queries == ["What is Sarsa?"]
    assert seen_bm25_queries == ["What is Sarsa?"]


def test_step6_decompose_import_fallback_when_module_missing(monkeypatch):
    """Verify HybridRetriever degrades gracefully if src.rag.retrieval.decompose is not yet merged."""
    ret = _make_stub_retriever(
        cfg_raw={"TOP_K": 2, "QUERY_DECOMPOSITION_ENABLED": True},
        parents={"p1": {"parent_id": "p1", "text": "Sarsa overview.", "word_count": 10}},
    )
    ret._dense_candidates = lambda *a, **kw: [{"chunk_id": "c1", "parent_id": "p1", "chunk_type": "text", "score": 0.8}]
    ret._bm25_candidates = lambda *a, **kw: []
    ret._label_matches = lambda *a, **kw: []
    ret._narrative_label_matches = lambda *a, **kw: []

    monkeypatch.setattr(hybrid_mod, "decompose_query", None)
    with patch.dict("sys.modules", {"src.rag.retrieval.decompose": None}):
        res = ret.retrieve("Compare Sarsa and Q-learning", k=2)
    assert len(res) == 1
    assert res[0]["parent_id"] == "p1"


def test_step10_query_stage_cache_eliminates_duplicate_dense_bm25_and_ce_calls():
    """Verify pipeline retrieval followed by retrieve_uncapped_k reuses dense/BM25/CE cache."""
    from eval_ragas_50 import retrieve_uncapped_k

    chunks = [
        {"chunk_id": "c1", "parent_id": "p1", "chunk_type": "text", "text": "Temporal difference learning"},
        {"chunk_id": "c2", "parent_id": "p2", "chunk_type": "text", "text": "Dynamic programming value iteration"},
    ]
    parents = {
        "p1": {"parent_id": "p1", "text": "Temporal difference learning updates estimates from estimates.", "word_count": 20},
        "p2": {"parent_id": "p2", "text": "Dynamic programming computes value functions iteratively.", "word_count": 20},
    }
    ret = _make_stub_retriever(
        cfg_raw={"TOP_K": 2, "CANDIDATE_POOL_SIZE": 10, "RERANKER_TOP_PARENTS": 10},
        parents=parents,
        chunk_map={c["chunk_id"]: c for c in chunks},
        bm25_chunks=chunks,
    )

    dense_calls = []
    bm25_calls = []
    predict_calls = []

    class CountingVS:
        def similarity_search_with_score(self, q, k=10, filter=None):
            dense_calls.append(q)
            return [
                (SimpleNamespace(metadata={"chunk_id": "c1"}, page_content=chunks[0]["text"]), 0.1),
                (SimpleNamespace(metadata={"chunk_id": "c2"}, page_content=chunks[1]["text"]), 0.3),
            ]

    class CountingBM25:
        def get_scores(self, toks):
            bm25_calls.append(tuple(toks))
            return [2.0, 5.0]

    class CountingReranker:
        tokenizer = None

        def predict(self, pairs):
            predict_calls.append(len(pairs))
            return [8.0 if "Temporal" in d else 1.0 for _, d in pairs]

    ret.vector_store = CountingVS()
    ret.bm25_index = CountingBM25()
    ret.reranker = CountingReranker()

    q = "What is temporal difference learning?"
    prod_hits = ret.retrieve(q, k=2)
    uncap_hits = retrieve_uncapped_k(SimpleNamespace(_hybrid=ret), q, k=10)

    assert [p["parent_id"] for p in prod_hits] == ["p1", "p2"]
    assert [p["parent_id"] for p in uncap_hits] == ["p1", "p2"]
    assert len(dense_calls) == 1
    assert len(bm25_calls) == 1
    assert len(predict_calls) == 1

    ret.clear_query_cache()
    ret.retrieve(q, k=2)
    assert len(dense_calls) == 2
    assert len(bm25_calls) == 2
    assert len(predict_calls) == 2


def test_step10_eval_rag_shares_single_retriever_in_both_init_orders(monkeypatch):
    """Verify eval_rag.retrieve() and _get_pipeline() share one DenseRetriever instance."""
    import eval_rag
    from src.rag import config as cfg_mod, pipeline as pipe_mod
    from src.rag.retrieval import dense as dense_mod

    created_retrievers = []

    class FakeDenseRetriever:
        def __init__(self, cfg, mode="hybrid"):
            self.cfg = cfg
            self.mode = mode
            created_retrievers.append(self)

    class FakePipeline:
        def __init__(self, cfg, k=None, llm=None, retrieval_mode=None, retriever=None):
            self.retriever = retriever if retriever is not None else FakeDenseRetriever(cfg)

    monkeypatch.setattr(cfg_mod, "load_config", lambda *a, **kw: SimpleNamespace(raw={"TOP_K": 5}))
    monkeypatch.setattr(dense_mod, "DenseRetriever", FakeDenseRetriever)
    monkeypatch.setattr(pipe_mod, "RAGPipeline", FakePipeline)
    monkeypatch.setattr(eval_rag, "_pipeline", None)
    monkeypatch.setattr(eval_rag, "_retriever", None)
    monkeypatch.setattr("eval_ragas_50.retrieve_uncapped_k", lambda r, q, k=10, **kw: [])

    # Order 1: retrieve() first, then _get_pipeline()
    eval_rag.retrieve("test query", k=10)
    pipe1 = eval_rag._get_pipeline()
    assert len(created_retrievers) == 1
    assert pipe1.retriever is eval_rag._retriever

    # Order 2: _get_pipeline() first, then retrieve()
    eval_rag._pipeline = None
    eval_rag._retriever = None
    created_retrievers.clear()
    pipe2 = eval_rag._get_pipeline()
    eval_rag.retrieve("test query", k=10)
    assert len(created_retrievers) == 1
    assert pipe2.retriever is eval_rag._retriever
