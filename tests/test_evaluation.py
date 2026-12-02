"""
test_evaluation.py — Comprehensive validation of RAG retrieval metrics and evaluation foundation.

Covers:
  1. Citation extraction.
  2. Coordinate-based chunk evaluation (legacy single-gold schema).
  3. Hit Rate vs. Conventional Recall separation.
  4. Multiple relevant chunks with explicit denominator R_q.
  5. Zero relevant candidates behavior.
  6. Parent deduplication by parent_id (preventing precision inflation).
  7. Fewer than K returned parents (strict K denominator).
  8. Multiple evidence locations (verified vs pending/rejected status filtering).
  9. Backward compatibility with legacy benchmark schema and metric keys.
 10. Paired bootstrap resampling with identical resampled indices.
"""

import json

from src.rag.evaluation.answer_metrics import extract_citations
from src.rag.evaluation.retrieval_metrics import (
    compute_dcg_at_k,
    compute_ndcg_at_k,
    compute_retrieval_metrics,
    evaluate_chunk,
    paired_bootstrap_test,
)
from src.rag.evaluation.ragas_eval import (
    prepare_ragas_records,
    records_to_hf_dataset,
    resolve_reference_contexts,
)


def test_extract_citations():
    """Verify regex extraction of in-text citations."""
    text = (
        "According to [Chapter 3, Section 3.1, p. 48] and [Chapter 4, p. 74], "
        "policy iteration converges to optimal policy [S1]."
    )
    citations = extract_citations(text)
    assert len(citations) == 3

    assert citations[0]["chapter"] == 3
    assert citations[0]["section"] == "3.1"
    assert citations[0]["page"] == 48

    assert citations[1]["chapter"] == 4
    assert citations[1]["page"] == 74

    assert citations[2]["source_label"] == "S1"


def test_evaluate_chunk_legacy():
    """Verify coordinate matching on legacy single gold_evidence schema."""
    q_item = {
        "question": "What is the Bellman optimality equation?",
        "question_type": "conceptual",
        "gold_evidence": {
            "chapter": 3,
            "section": "3.6",
            "printed_page": 63,
        },
    }

    # Exact match: chapter, section, and page within tolerance
    c_match = {
        "chapter_no": 3,
        "section_title": "3.6 Optimal Value Functions",
        "min_page_no": 62,
        "max_page_no": 64,
        "text": "The Bellman optimality equation expresses the fact that the value...",
    }
    label, _ = evaluate_chunk(q_item, c_match)
    assert label == "highly_relevant"

    # Mismatched chapter
    c_mismatch = {
        "chapter_no": 9,
        "section_title": "9.1 On-policy Prediction",
        "min_page_no": 198,
        "max_page_no": 200,
        "text": "Linear function approximation...",
    }
    label2, _ = evaluate_chunk(q_item, c_mismatch)
    assert label2 == "irrelevant"


def test_hit_rate_vs_conventional_recall():
    """
    Demonstrate that Hit Rate@K (binary 1/0) and Conventional Recall@K
    (retrieved / total_relevant) are fundamentally distinct metrics.
    """
    # Total relevant chunks in corpus for this question: R_q = 4
    # Retrieved in top 5: 2 relevant chunks, 3 irrelevant chunks
    question_data = [
        {
            "total_relevant_chunks": 4,
            "retrieved": [
                {"relevance_label": "highly_relevant"},
                {"relevance_label": "irrelevant"},
                {"relevance_label": "relevant"},
                {"relevance_label": "irrelevant"},
                {"relevance_label": "irrelevant"},
            ],
        }
    ]

    metrics = compute_retrieval_metrics(question_data, mode="strict", k=5)

    # Hit Rate is 1.0 because at least 1 relevant chunk was retrieved
    assert metrics["hit_rate@5"] == 1.0
    assert metrics["candidate_hit_rate@5"] == 1.0

    # Conventional Recall is 2 / 4 = 0.50 because only 2 of 4 relevant chunks were retrieved
    assert metrics["candidate_recall@5"] == 0.5

    # Precision is 2 / 5 = 0.40
    assert metrics["precision@5"] == 0.4


def test_multiple_relevant_chunks_with_denominator():
    """Verify candidate recall calculation across multiple questions with denominators."""
    questions = [
        {
            "total_relevant_chunks": 5,
            "retrieved": [
                {"relevance_label": "highly_relevant"},
                {"relevance_label": "relevant"},
                {"relevance_label": "irrelevant"},
            ],
        },
        {
            "total_relevant_chunks": 2,
            "retrieved": [
                {"relevance_label": "highly_relevant"},
                {"relevance_label": "relevant"},
                {"relevance_label": "irrelevant"},
            ],
        },
    ]

    metrics = compute_retrieval_metrics(questions, mode="strict", k=3)
    # Q1: 2/5 = 0.40; Q2: 2/2 = 1.0 -> Mean: (0.4 + 1.0) / 2 = 0.70
    assert metrics["candidate_recall@3"] == 0.70
    assert metrics["hit_rate@3"] == 1.0


def test_zero_relevant_candidates():
    """Verify behavior when no retrieved results are relevant."""
    questions = [
        {
            "retrieved": [
                {"relevance_label": "irrelevant"},
                {"relevance_label": "irrelevant"},
            ]
        }
    ]
    metrics = compute_retrieval_metrics(questions, mode="strict", k=2)
    assert metrics["hit_rate@2"] == 0.0
    assert metrics["precision@2"] == 0.0
    assert metrics["mrr@2"] == 0.0
    assert metrics["ndcg@2"] == 0.0
    assert metrics["top1_accuracy"] == 0.0


def test_duplicate_parent_deduplication():
    """
    Verify that duplicate parents (e.g. multiple children mapped to the same parent section)
    do NOT count as separate hits and do NOT inflate Parent Precision.
    """
    question = {
        "total_relevant_parents": 2,
        "retrieved": [
            {"parent_id": "ch03_sec3.5", "relevance_label": "highly_relevant"},
            {"parent_id": "ch03_sec3.5", "relevance_label": "highly_relevant"},  # Duplicate!
            {"parent_id": "ch03_sec3.6", "relevance_label": "relevant"},
            {"parent_id": "ch04_sec4.1", "relevance_label": "irrelevant"},
        ],
    }

    metrics = compute_retrieval_metrics([question], mode="strict", k=4)

    # Without deduplication, precision would be 3 / 4 = 0.75.
    # With parent deduplication, only 2 unique parents are relevant -> 2 / 4 = 0.50.
    assert metrics["parent_precision@4"] == 0.50
    assert metrics["precision@4"] == 0.50

    # Parent hit rate is still 1.0
    assert metrics["parent_hit_rate@4"] == 1.0

    # Parent recall is 2 / 2 = 1.0
    assert metrics["parent_recall@4"] == 1.0


def test_fewer_than_k_returned_parents():
    """Verify that Precision@K always uses K as denominator even when fewer items are returned."""
    question = {
        "retrieved": [
            {"parent_id": "ch01_sec1.1", "relevance_label": "relevant"},
            {"parent_id": "ch01_sec1.2", "relevance_label": "irrelevant"},
        ]
    }
    metrics = compute_retrieval_metrics([question], mode="strict", k=4)
    # 1 relevant out of 4 requested -> 1 / 4 = 0.25
    assert metrics["parent_precision@4"] == 0.25
    assert metrics["precision@4"] == 0.25


def test_multiple_evidence_locations_verified_vs_pending_rejected():
    """
    Verify multiple evidence locations schema:
      - Only 'verified' locations are accepted as valid evidence.
      - 'pending' and 'rejected' locations are ignored.
    """
    q_item = {
        "question": "What is importance sampling?",
        "question_type": "conceptual",
        "evidence_locations": [
            {
                "location_id": "loc_01",
                "chapter": 5,
                "section": "5.5",
                "printed_page": 103,
                "verification_status": "verified",
                "notes": "Primary definition",
            },
            {
                "location_id": "loc_02",
                "chapter": 5,
                "section": "5.6",
                "printed_page": 105,
                "verification_status": "verified",
                "notes": "Secondary application",
            },
            {
                "location_id": "loc_03",
                "chapter": 7,
                "section": "7.3",
                "printed_page": 148,
                "verification_status": "pending",
                "notes": "Unverified candidate",
            },
            {
                "location_id": "loc_04",
                "chapter": 2,
                "section": "2.5",
                "printed_page": 32,
                "verification_status": "rejected",
                "notes": "Invalid location",
            },
        ],
    }

    # Match secondary verified location (5.6, p. 105)
    c_sec56 = {
        "chapter_no": 5,
        "section_title": "5.6 Off-policy Monte Carlo Control",
        "min_page_no": 104,
        "max_page_no": 106,
        "text": "Off-policy control using weighted importance sampling...",
    }
    label1, _ = evaluate_chunk(q_item, c_sec56)
    assert label1 == "highly_relevant"

    # Match pending location (7.3, p. 148) -> should NOT match as verified
    c_sec73 = {
        "chapter_no": 7,
        "section_title": "7.3 Off-policy n-step",
        "min_page_no": 147,
        "max_page_no": 149,
        "text": "Off-policy with importance sampling...",
    }
    label2, _ = evaluate_chunk(q_item, c_sec73)
    assert label2 == "irrelevant"

    # Match rejected location (2.5, p. 32) -> should NOT match
    c_sec25 = {
        "chapter_no": 2,
        "section_title": "2.5 Tracking a Nonstationary Problem",
        "min_page_no": 32,
        "max_page_no": 33,
        "text": "Averaging rewards...",
    }
    label3, _ = evaluate_chunk(q_item, c_sec25)
    assert label3 == "irrelevant"


def test_backward_compatibility_legacy_schema():
    """Verify that existing benchmark structure and legacy metric keys are preserved."""
    questions_data = [
        {
            "gold_evidence": {"chunk_ids": [1]},
            "retrieved": [
                {"relevance_label": "highly_relevant"},
                {"relevance_label": "irrelevant"},
                {"relevance_label": "relevant"},
                {"relevance_label": "irrelevant"},
                {"relevance_label": "irrelevant"},
            ],
        },
        {
            "gold_evidence": {"chunk_ids": [1]},
            "retrieved": [
                {"relevance_label": "irrelevant"},
                {"relevance_label": "relevant"},
                {"relevance_label": "irrelevant"},
                {"relevance_label": "irrelevant"},
                {"relevance_label": "irrelevant"},
            ],
        },
    ]

    metrics = compute_retrieval_metrics(questions_data, mode="strict", k=5)

    # Legacy assertions from original test
    assert metrics["precision@5"] == 0.3  # (2/5 + 1/5) / 2 = 0.3
    assert metrics["hit_rate@5"] == 1.0
    assert metrics["recall@5"] == 1.0  # Legacy alias to hit rate
    assert metrics["top1_accuracy"] == 0.5

    # New standard keys
    assert "candidate_hit_rate@5" in metrics
    assert "parent_hit_rate@5" in metrics
    assert "parent_precision@5" in metrics
    assert "mrr@5" in metrics
    assert "ndcg@5" in metrics


def test_paired_bootstrap_resampling():
    """
    Verify paired bootstrap hypothesis testing:
      - Uses identical question indices across paired configurations.
      - Identical distributions yield mean diff 0 and non-significant p-value.
      - Superior treatment yields positive diff and significant p-value when power permits.
    """
    scores_baseline = [0.0] * 25 + [1.0] * 25  # Mean 0.50
    scores_treatment = [1.0] * 40 + [0.0] * 10  # Mean 0.80

    result = paired_bootstrap_test(
        scores_baseline,
        scores_treatment,
        n_resamples=1000,
        ci_level=0.95,
        random_seed=42,
    )

    assert result["n_questions"] == 50
    assert result["mean_baseline"] == 0.50
    assert result["mean_treatment"] == 0.80
    assert result["mean_difference"] == 0.30
    assert result["ci_lower"] > 0.0
    assert result["ci_upper"] > result["ci_lower"]
    assert result["statistically_significant"] is True
    assert result["p_value"] < 0.05

    # Test identical inputs
    res_identical = paired_bootstrap_test(
        scores_baseline,
        scores_baseline,
        n_resamples=500,
        random_seed=42,
    )
    assert res_identical["mean_difference"] == 0.0
    assert res_identical["ci_lower"] <= 0.0 <= res_identical["ci_upper"]
    assert res_identical["statistically_significant"] is False


def test_ndcg_multiple_relevant_results():
    """
    Verify cumulative graded NDCG with multiple relevant results in the candidate pool.
    All positive grades must contribute to DCG, and IDCG must be computed from ideal descending order.
    """
    # Actual grades at ranks 1..4: Grade 3, Grade 0, Grade 2, Grade 1
    grades = [3, 0, 2, 1]
    k = 4

    dcg = compute_dcg_at_k(grades, k=k)
    # DCG = (2^3-1)/log2(2) + 0 + (2^2-1)/log2(4) + (2^1-1)/log2(5)
    # DCG = 7/1.0 + 0 + 3/2.0 + 1/2.32193 = 7.0 + 1.5 + 0.43068 = 8.93068
    assert round(dcg, 4) == 8.9307

    # Ideal order: [3, 2, 1, 0]
    # IDCG = (2^3-1)/log2(2) + (2^2-1)/log2(3) + (2^1-1)/log2(4) + 0
    # IDCG = 7/1.0 + 3/1.58496 + 1/2.0 = 7.0 + 1.89279 + 0.5 = 9.39279
    ndcg = compute_ndcg_at_k(grades, k=k)
    expected_ndcg = 8.93068 / 9.39279  # ~0.9508
    assert round(ndcg, 4) == round(expected_ndcg, 4)

    # When actual ranking is already sorted descending, NDCG must be exactly 1.0
    perfect_grades = [3, 2, 1, 0]
    assert compute_ndcg_at_k(perfect_grades, k=k) == 1.0


def test_ndcg_different_relevance_grades():
    """
    Verify that higher relevance grades earlier in the ranking strictly dominate lower grades.
    """
    k = 4
    # Single grade 3 at varying ranks
    score_rank1 = compute_ndcg_at_k([3, 0, 0, 0], k=k)
    score_rank2 = compute_ndcg_at_k([0, 3, 0, 0], k=k)
    score_rank3 = compute_ndcg_at_k([0, 0, 3, 0], k=k)
    score_rank4 = compute_ndcg_at_k([0, 0, 0, 3], k=k)

    assert score_rank1 == 1.0
    assert score_rank1 > score_rank2 > score_rank3 > score_rank4

    # Grade 3 at rank 2 vs Grade 2 at rank 2
    g3_rank2 = compute_dcg_at_k([0, 3, 0, 0], k=k)
    g2_rank2 = compute_dcg_at_k([0, 2, 0, 0], k=k)
    assert g3_rank2 > g2_rank2  # 7 / log2(3) > 3 / log2(3)


def test_ndcg_empty_relevance_and_zero_idcg():
    """
    Verify safe handling of empty inputs, zero relevance, and zero IDCG without ZeroDivisionError.
    """
    # Empty list
    assert compute_dcg_at_k([], k=4) == 0.0
    assert compute_ndcg_at_k([], k=4) == 0.0

    # All zeros
    assert compute_dcg_at_k([0, 0, 0, 0], k=4) == 0.0
    assert compute_ndcg_at_k([0, 0, 0, 0], k=4) == 0.0

    # Non-positive k
    assert compute_dcg_at_k([3, 2, 1], k=0) == 0.0
    assert compute_ndcg_at_k([3, 2, 1], k=0) == 0.0
    assert compute_ndcg_at_k([3, 2, 1], k=-1) == 0.0


def test_ndcg_explicit_ideal_grades():
    """
    Verify that explicit ideal_grades overrides sorting the retrieved grades.
    """
    # Retrieved has only Grade 2 at rank 1: [2, 0, 0, 0]
    # But ideal available grades in corpus are [3, 2]
    retrieved_grades = [2, 0, 0, 0]
    ideal_grades = [3, 2]

    # Without ideal_grades, NDCG would be 1.0 because [2, 0, 0, 0] is self-optimal
    assert compute_ndcg_at_k(retrieved_grades, k=4) == 1.0

    # With ideal_grades=[3, 2]:
    # DCG = (2^2-1)/log2(2) = 3.0
    # IDCG = (2^3-1)/log2(2) + (2^2-1)/log2(3) = 7.0 + 1.89279 = 8.89279
    # NDCG = 3.0 / 8.89279 = 0.33737
    ndcg_with_ideal = compute_ndcg_at_k(retrieved_grades, k=4, ideal_grades=ideal_grades)
    assert round(ndcg_with_ideal, 4) == round(3.0 / (7.0 + (3.0 / 1.5849625)), 4)
    assert ndcg_with_ideal < 0.5


def test_ragas_dataset_construction(tmp_path):
    """
    Verify preparation of standardized RAGAS records with all 5 required fields.
    """
    bench_file = tmp_path / "mock_bench.json"
    parents_file = tmp_path / "mock_parents.json"

    bench_data = [
        {
            "question_id": "Q001",
            "question": "What is an MDP?",
            "expected_answer": "A Markov Decision Process is a 5-tuple...",
            "gold_evidence": {"chapter": 3, "section": "3.1", "printed_page": 48},
        }
    ]
    parents_data = [
        {
            "parent_id": "parent-0050",
            "chapter": 3,
            "section": "3.1",
            "text": "A Markov Decision Process provides a formal framework...",
        }
    ]

    import json
    with open(bench_file, "w", encoding="utf-8") as f:
        json.dump(bench_data, f)
    with open(parents_file, "w", encoding="utf-8") as f:
        json.dump(parents_data, f)

    class MockPipeline:
        def query(self, question):
            return {
                "answer": "An MDP is a formal framework for sequential decision making.",
                "sources": [{"text": "A Markov Decision Process provides a formal framework..."}],
                "retrieval_latency_ms": 15.0,
                "generation_latency_ms": 120.0,
                "total_latency_ms": 135.0,
                "status": "success",
            }

    records = prepare_ragas_records(
        benchmark_path=str(bench_file),
        parents_path=str(parents_file),
        pipeline=MockPipeline(),
    )

    assert len(records) == 1
    r = records[0]
    assert r["question_id"] == "Q001"
    assert r["user_input"] == "What is an MDP?"
    assert "formal framework" in r["response"]
    assert len(r["retrieved_contexts"]) == 1
    assert "formal framework" in r["retrieved_contexts"][0]
    assert "Markov Decision Process" in r["reference"]
    assert len(r["reference_contexts"]) == 1
    assert "formal framework" in r["reference_contexts"][0]
    assert r["status"] == "success"

    # Convert to HuggingFace Dataset
    hf_ds = records_to_hf_dataset(records)
    assert len(hf_ds) == 1
    assert set(hf_ds.column_names) == {
        "user_input", "response", "retrieved_contexts", "reference", "reference_contexts"
    }


def test_ragas_missing_reference_fields():
    """
    Verify resolution of reference contexts when coordinates or parents are missing.
    Under the repaired policy, expected_answer is NOT silently substituted unless allow_fallback=True.
    """
    # Empty gold without explicit fallback permission returns empty list
    ctx = resolve_reference_contexts({}, {}, {}, fallback_text="Fallback text answer.", allow_fallback=False)
    assert ctx == []

    # If allow_fallback=True is explicitly granted, fallback text is permitted
    ctx_fallback = resolve_reference_contexts({}, {}, {}, fallback_text="Fallback text answer.", allow_fallback=True)
    assert ctx_fallback == ["Fallback text answer."]

    # Mismatched coordinates without allow_fallback returns empty list
    ctx2 = resolve_reference_contexts(
        {"chapter": 99, "section": "99.9"},
        {},
        {},
        fallback_text="Fallback definition.",
        allow_fallback=False,
    )
    assert ctx2 == []


def test_ragas_ollama_generation_failure(tmp_path):
    """
    Verify robust error handling when the LLM generator fails or times out.
    """
    bench_file = tmp_path / "mock_bench.json"
    parents_file = tmp_path / "mock_parents.json"

    bench_data = [
        {
            "question_id": "Q_FAIL",
            "question": "Will this fail?",
            "expected_answer": "Yes.",
            "gold_evidence": {},
        }
    ]
    with open(bench_file, "w", encoding="utf-8") as f:
        json.dump(bench_data, f)
    with open(parents_file, "w", encoding="utf-8") as f:
        json.dump([], f)

    class FailingPipeline:
        def query(self, question):
            raise ConnectionError("Ollama service unreachable on port 11434")

    records = prepare_ragas_records(
        benchmark_path=str(bench_file),
        parents_path=str(parents_file),
        pipeline=FailingPipeline(),
    )

    assert len(records) == 1
    assert records[0]["status"] == "error"
    assert "Ollama service unreachable" in records[0]["response"]
    assert records[0]["retrieved_contexts"] == [""]


def test_ragas_output_serialization(tmp_path):
    """
    Verify that generated RAGAS records serialize to JSON without encoding or data corruption.
    """
    out_file = tmp_path / "ragas_output.json"
    records = [
        {
            "question_id": "Q001",
            "user_input": "Test query with mathematical notation: $v_*(s) = \\max_a q_*(s,a)$",
            "response": "Optimal value function definition.",
            "retrieved_contexts": ["Mathematical passage with symbols: π, λ, γ."],
            "reference": "Reference answer.",
            "reference_contexts": ["Ground truth context."],
            "status": "success",
            "latency": {"retrieval_ms": 10.5, "generation_ms": 250.0, "total_ms": 260.5},
        }
    ]

    import json
    with open(out_file, "w", encoding="utf-8") as f:
        json.dump(records, f, indent=2, ensure_ascii=False)

    assert out_file.exists()
    with open(out_file, "r", encoding="utf-8") as f:
        loaded = json.load(f)

    assert len(loaded) == 1
    assert "v_*(s)" in loaded[0]["user_input"]
    assert "π, λ, γ" in loaded[0]["retrieved_contexts"][0]


def test_reference_context_lookup_and_normalization():
    """
    Verify coordinate resolution with chapter_no, section_title markdown normalization,
    and verify that fallback expected_answer is NOT silently substituted.
    """
    from src.rag.evaluation.ragas_eval import (
        clean_section_title,
        extract_section_prefix,
        resolve_reference_contexts,
    )

    # Test title cleaning and prefix extraction
    assert clean_section_title("**1.1 Reinforcement Learning**") == "1.1 Reinforcement Learning"
    assert clean_section_title("**2.1 An** _n_ **-Armed Bandit Problem**") == "2.1 An n -Armed Bandit Problem"
    assert extract_section_prefix("**1.1 Reinforcement Learning**") == "1.1"
    assert extract_section_prefix("**13.4 Policy Gradient Theorem**") == "13.4"

    # Mock parents index using real schema
    parents_by_coord = {
        (1, "1.1"): [
            {"parent_id": "p12", "chapter_no": 1, "section_title": "**1.1 Reinforcement Learning**", "min_page_no": 2, "max_page_no": 3, "text": "Passage A"},
            {"parent_id": "p14", "chapter_no": 1, "section_title": "**1.1 Reinforcement Learning**", "min_page_no": 2, "max_page_no": 5, "text": "Passage B"},
        ]
    }
    parents_by_id = {"p12": parents_by_coord[(1, "1.1")][0], "p14": parents_by_coord[(1, "1.1")][1]}

    # Test resolution with printed_page refinement
    gold = {"chapter": 1, "section": "1.1", "printed_page": 2}
    contexts, resolved, note = resolve_reference_contexts(
        gold=gold,
        parents_by_coord=parents_by_coord,
        parents_by_id=parents_by_id,
        allow_fallback=False,
        fallback_text="Silent expected answer",
        return_metadata=True,
    )
    assert resolved is True
    assert len(contexts) >= 1
    assert "Passage A" in contexts
    assert "Silent expected answer" not in contexts

    # Test unresolved coordinate: must NOT substitute fallback_text when allow_fallback=False
    bad_gold = {"chapter": 99, "section": "99.9", "printed_page": 999}
    unresolved_ctx, unres_flag, unres_note = resolve_reference_contexts(
        gold=bad_gold,
        parents_by_coord=parents_by_coord,
        parents_by_id=parents_by_id,
        allow_fallback=False,
        fallback_text="Should never appear",
        return_metadata=True,
    )
    assert unresolved_ctx == []
    assert unres_flag is False
    assert "unresolved_coordinate" in unres_note


def test_real_benchmark_reference_context_coverage(tmp_path):
    """
    Verify reference-context resolution coverage statistics without relying on deleted legacy benchmark files.
    """
    from src.rag.evaluation.ragas_eval import verify_reference_context_coverage

    parents = [
        {
            "parent_id": "p1",
            "chapter_no": 1,
            "section_title": "**1.1 Reinforcement Learning**",
            "min_page_no": 2,
            "max_page_no": 3,
            "text": "Reinforcement learning is learning what to do so as to maximize a numerical reward signal.",
        },
        {
            "parent_id": "p2",
            "chapter_no": 2,
            "section_title": "**2.1 A k-armed Bandit Problem**",
            "min_page_no": 25,
            "max_page_no": 27,
            "text": "You are faced repeatedly with a choice among k different options, or actions.",
        },
    ]
    benchmark = [
        {
            "question_id": "Q1",
            "gold_evidence": {"chapter": 1, "section": "1.1", "printed_page": 2},
        },
        {
            "question_id": "Q2",
            "gold_evidence": {"chapter": 2, "section": "2.1", "printed_page": 26},
        },
        {
            "question_id": "Q3",
            "gold_evidence": {"chapter": 99, "section": "99.9", "printed_page": 999},
        },
    ]
    parents_file = tmp_path / "parents.json"
    bench_file = tmp_path / "bench.json"
    parents_file.write_text(json.dumps(parents), encoding="utf-8")
    bench_file.write_text(json.dumps(benchmark), encoding="utf-8")

    report = verify_reference_context_coverage(
        benchmark_path=str(bench_file),
        parents_path=str(parents_file),
    )
    assert report["total_questions"] == 3
    assert report["resolved_count"] == 2
    assert report["unresolved_count"] == 1
    assert report["resolution_rate"] == round(2 / 3, 4)
    assert report["unresolved_qids"] == ["Q3"]


def test_assign_benchmark_ids_resolves_collisions_and_rejects_dups():
    """Verify collision-free deterministic IDs and explicit duplicate-ID rejection."""
    import pytest
    import eval_rag

    rows = [
        {"q": "What is shown in the figure?", "ref": "Ref A", "gold_pages": [89, 90], "type": "image", "src": "synthetic"},
        {"q": "What is shown in the figure?", "ref": "Ref B", "gold_pages": [126], "type": "image", "src": "synthetic"},
        {"q": "Unique question?", "ref": "42", "gold_pages": [10], "type": "text", "src": "synthetic"},
    ]
    assigned = eval_rag.assign_benchmark_ids(rows)
    ids = [r["id"] for r in assigned]
    assert len(ids) == 3
    assert len(set(ids)) == 3
    assert assigned[0]["id"].startswith("e1818985_")
    assert assigned[1]["id"].startswith("e1818985_")
    assert assigned[0]["id"] != assigned[1]["id"]
    # Determinism check
    assert ids == [r["id"] for r in eval_rag.assign_benchmark_ids(rows)]

    # Explicit duplicate IDs must raise ValueError
    dup_rows = [
        {"id": "same_id", "q": "Question 1", "type": "text"},
        {"id": "same_id", "q": "Question 2", "type": "text"},
    ]
    with pytest.raises(ValueError, match="Duplicate"):
        eval_rag.assign_benchmark_ids(dup_rows)


def test_real_testset_unique_ids_all_48():
    """Verify live testset.jsonl yields 48 unique deterministic IDs preserving 45 non-colliding hashes."""
    import eval_rag

    dev_rows = eval_rag.load_testset(handwritten_path="", v2_path="")
    assert len(dev_rows) == 48
    dev_ids = [r["id"] for r in dev_rows]
    assert len(set(dev_ids)) == 48

    all_rows = eval_rag.load_testset()
    all_ids = [r["id"] for r in all_rows]
    assert len(all_ids) == len(set(all_ids))


def test_citation_preprocessing_preserves_facts_and_extracts_tags():
    """Verify [S#] / (S#) / <sup> cleanup removes markers while preserving factual text and extracting citations."""
    import eval_rag

    raw = "TD(lambda) bridges Monte Carlo and DP methods [S1, S2]. The return is _G_<sub>t</sub> [S3]."
    cits = eval_rag.extract_answer_citations(raw)
    assert cits == ["[S1, S2]", "[S3]"]

    cleaned = eval_rag.clean_answer_for_nli(raw)
    assert "[S1" not in cleaned
    assert "[S3]" not in cleaned
    assert "<sub>" not in cleaned
    assert "TD(lambda) bridges Monte Carlo and DP methods" in cleaned
    assert "G t" in cleaned

    # Bare short answer with [S2] drops to 3 tokens after citation cleanup
    short_cleaned = eval_rag.clean_answer_for_nli("To estimate _q∗_. [S2]")
    assert len(short_cleaned.split()) == 3
    assert eval_rag.clean_sentences("To estimate _q∗_. [S2]", min_words=4) == []


def test_score_complete_status_accounting_and_denominators(tmp_path, monkeypatch):
    """Verify score() accounts for every benchmark record including missing, invalid, abstained, and short answers."""
    import sys
    import types
    import numpy as np
    import eval_rag

    bench = [
        {"q": "Question one evaluated cleanly?", "ref": "Alpha beta gamma delta", "gold_pages": [1], "type": "text"},
        {"q": "Question two short valid answer?", "ref": "31", "gold_pages": [2], "type": "table"},
        {"q": "Question three abstained?", "ref": "Foo", "gold_pages": [3], "type": "text"},
        {"q": "Question four empty output?", "ref": "Bar", "gold_pages": [4], "type": "text"},
        {"q": "Question five missing from answers?", "ref": "Baz", "gold_pages": [5], "type": "text"},
    ]
    with open(tmp_path / "testset.jsonl", "w", encoding="utf-8") as f:
        for b in bench:
            f.write(json.dumps(b) + "\n")

    loaded = eval_rag.load_testset(testset_path=str(tmp_path / "testset.jsonl"), handwritten_path=str(tmp_path / "missing.jsonl"))
    answers = [
        {
            "id": loaded[0]["id"],
            "answer": "Alpha beta gamma delta epsilon is clearly stated here [S1].",
            "contexts": ["Alpha beta gamma delta epsilon is clearly stated here in the book."],
            "latency": 1.0,
            "retrieved": [{"parent_id": "p1", "pages": [1]}],
        },
        {
            "id": loaded[1]["id"],
            "answer": "31",
            "contexts": ["Chapter 2 starts on page 31."],
            "latency": 1.0,
            "retrieved": [{"parent_id": "p2", "pages": [2]}],
        },
        {
            "id": loaded[2]["id"],
            "answer": "I couldn't find this in the textbook.",
            "contexts": ["Unrelated context words here."],
            "latency": 1.0,
            "retrieved": [{"parent_id": "p3", "pages": [3]}],
        },
        {
            "id": loaded[3]["id"],
            "answer": "   ",
            "contexts": ["Context"],
            "latency": 1.0,
            "retrieved": [],
        },
    ]
    with open(tmp_path / "answers.jsonl", "w", encoding="utf-8") as f:
        for a in answers:
            f.write(json.dumps(a) + "\n")

    class FakeCrossEncoder:
        def __init__(self, *args, **kwargs):
            self.model = types.SimpleNamespace(config=types.SimpleNamespace(id2label={0: "contradiction", 1: "entailment", 2: "neutral"}))

        def predict(self, pairs, **kwargs):
            return np.array([[0.1, 0.85, 0.05] for _ in pairs])

    monkeypatch.setitem(sys.modules, "sentence_transformers", types.SimpleNamespace(CrossEncoder=FakeCrossEncoder))
    eval_rag.score(work_dir=str(tmp_path), strict_ids=True)

    res = json.loads((tmp_path / "results.json").read_text(encoding="utf-8"))
    assert res["n_questions"] == 5
    assert res["status_counts"] == {"evaluated": 2, "abstained": 1, "invalid_answer": 1, "missing_output": 1}
    assert res["faithfulness_status_counts"] == {
        "evaluated": 1,
        "excluded_too_short": 1,
        "abstained": 1,
        "invalid_answer": 1,
        "missing_output": 1,
    }
    assert res["denominators"]["faithfulness_nli"] == {"evaluated_n": 1, "total_n": 5}
    assert res["denominators"]["faithfulness_nli_sent"] == {"evaluated_n": 1, "total_n": 5}
    assert res["denominators"]["faithfulness_short_answer"] == {"evaluated_n": 1, "total_n": 5}
    assert res["denominators"]["faithfulness_nli_sent_plus_short"] == {"evaluated_n": 2, "total_n": 5}
    assert res["overall"]["faithfulness_nli"]["mean"] == 1.0
    assert res["overall"]["faithfulness_short_answer"]["mean"] == 1.0


def test_short_answer_faithfulness_categories_and_false_positive_guards():
    """Verify short-answer verification covers all 5 categories while strictly rejecting hallucinations."""
    import types
    import numpy as np
    import eval_rag

    # 1. Structured Markdown table numeric lookup: right column ('35') vs wrong column ('15')
    table_ctx = [
        "| | _Elapsed Time_ | _Predicted_ | _Predicted_ |\n"
        "|---|---|---|---|\n"
        "| _State_ | _(minutes)_ | _Time to Go_ | _Total Time_ |\n"
        "| exiting highway | 20 | 15 | 35 |\n"
    ]
    r_ok = eval_rag.evaluate_short_answer_faithfulness(
        "What is the predicted total travel time when exiting the highway?",
        "35 minutes",
        table_ctx,
    )
    assert r_ok["status"] == "evaluated" and r_ok["score"] == 1.0 and r_ok["method"] == "structured_table"

    r_wrong_col = eval_rag.evaluate_short_answer_faithfulness(
        "What is the predicted total travel time when exiting the highway?",
        "15 minutes",
        table_ctx,
    )
    assert r_wrong_col["status"] == "evaluated" and r_wrong_col["score"] == 0.0

    # 2. Table dimension question with NO retrieved table must be rejected (0.0) even if word appears in prose
    prose_without_table = ["At each cell, four actions are possible: north, south, east, and west."]
    r_no_tbl = eval_rag.evaluate_short_answer_faithfulness(
        "What is the number of columns in the table?",
        "Four",
        prose_without_table,
    )
    assert r_no_tbl["status"] == "evaluated" and r_no_tbl["score"] == 0.0 and r_no_tbl["method"] == "table_dimension"

    r_valid_dim = eval_rag.evaluate_short_answer_faithfulness(
        "What is the number of columns in the table?",
        "4",
        table_ctx,
    )
    assert r_valid_dim["status"] == "evaluated" and r_valid_dim["score"] == 1.0

    # 3. TOC numeric page lookup with OCR word-split normalization
    toc_ctx = ["|**5** **Mo**|**nte Carlo Methods** **113**|\n|5.1|Monte Carlo Prediction . . . . 114|"]
    assert eval_rag.evaluate_short_answer_faithfulness(
        "What is the page number where Monte Carlo Methods start?", "113", toc_ctx
    )["score"] == 1.0
    assert eval_rag.evaluate_short_answer_faithfulness(
        "What is the page number where Monte Carlo Methods start?", "114", toc_ctx
    )["score"] == 0.0

    # 4. Abstention routed cleanly without inflating faithfulness score
    r_abs = eval_rag.evaluate_short_answer_faithfulness(
        "What is the discount factor?",
        "I couldn't find this in the textbook.",
        prose_without_table,
    )
    assert r_abs["status"] == "abstained" and r_abs["score"] is None

    # 5. Single-term, formula, and short-definition via core evidence + strict contextualized NLI
    class SelectiveNLI:
        def predict(self, pairs, **kwargs):
            out = []
            for prem, hyp in pairs:
                entails = (
                    ("Figure 6.9: Sarsa" in prem and "Sarsa" in hyp)
                    or ("to estimate q" in prem.lower() and "estimate q" in hyp.lower())
                    or ("[-4π, 4π]" in prem and "[-4π, 4π]" in hyp)
                )
                out.append([0.05, 0.90, 0.05] if entails else [0.10, 0.10, 0.80])
            return np.array(out)

    nli = SelectiveNLI()
    assert eval_rag.evaluate_short_answer_faithfulness(
        "What is the name of the algorithm shown in Figure 6.9?",
        "Sarsa",
        ["Figure 6.9: Sarsa: An on-policy TD control algorithm. Note Q-learning differs."],
        nli=nli,
        ent_idx=1,
    )["score"] == 1.0
    assert eval_rag.evaluate_short_answer_faithfulness(
        "What is the name of the algorithm shown in Figure 6.9?",
        "Q-learning",
        ["Figure 6.9: Sarsa: An on-policy TD control algorithm. Note Q-learning differs."],
        nli=nli,
        ent_idx=1,
    )["score"] == 0.0
    assert eval_rag.evaluate_short_answer_faithfulness(
        "What is the primary goal of using Monte Carlo methods to estimate action values?",
        "To estimate _q∗_. [S2]",
        ["One of our primary goals for Monte Carlo methods is to estimate q∗ cleanly."],
        nli=nli,
        ent_idx=1,
    )["score"] == 1.0
    assert eval_rag.evaluate_short_answer_faithfulness(
        "What is the primary goal of using Monte Carlo methods to estimate action values?",
        "To maximize loss.",
        ["One of our primary goals for Monte Carlo methods is to estimate q∗ cleanly."],
        nli=nli,
        ent_idx=1,
    )["score"] == 0.0
    assert eval_rag.evaluate_short_answer_faithfulness(
        "What is the range of the angular velocity θ̇_1 in Acrobot?",
        "θ̇_1 ∈ [-4π, 4π]",
        ["In Acrobot, angular velocities satisfy θ̇_1 ∈ [-4π, 4π] and θ̇_2 ∈ [-9π, 9π]."],
        nli=nli,
        ent_idx=1,
    )["score"] == 1.0
    assert eval_rag.evaluate_short_answer_faithfulness(
        "What is the range of the angular velocity θ̇_1 in Acrobot?",
        "θ̇_1 ∈ [-9π, 9π]",
        ["In Acrobot, angular velocities satisfy θ̇_1 ∈ [-4π, 4π] and θ̇_2 ∈ [-9π, 9π]."],
        nli=nli,
        ent_idx=1,
    )["score"] == 0.0


def test_load_testset_preserves_src_and_scores_dev_non_deictic(tmp_path, monkeypatch):
    """Verify load_testset preserves explicit src/sets filtering and score() emits src:dev_non_deictic."""
    import sys
    import types
    import numpy as np
    import eval_rag

    bench = [
        {"id": "097a45aa", "src": "dev", "q": "Deictic Q1?", "ref": "A1", "gold_pages": [158], "type": "table"},
        {"id": "clean001", "src": "dev", "q": "Clean Q2?", "ref": "A2", "gold_pages": [10], "type": "text"},
        {"id": "d2_ans01", "src": "dev2", "q": "Dev2 ans?", "ref": "A3", "gold_pages": [20], "type": "text", "answerable": True},
        {"id": "d2_una01", "src": "dev2", "q": "Dev2 unans?", "ref": None, "gold_pages": [], "type": "unanswerable", "answerable": False},
    ]
    (tmp_path / "testset.jsonl").write_text("\n".join(json.dumps(r) for r in bench) + "\n", encoding="utf-8")

    # Verify load_testset preserves explicit src instead of overwriting with 'dev'
    loaded = eval_rag.load_testset(testset_path=str(tmp_path / "testset.jsonl"), handwritten_path="", v2_path="")
    assert [r["src"] for r in loaded] == ["dev", "dev", "dev2", "dev2"]
    filtered = eval_rag.load_testset(
        testset_path=str(tmp_path / "testset.jsonl"), handwritten_path="", v2_path="", sets=["dev2"]
    )
    assert [r["id"] for r in filtered] == ["d2_ans01", "d2_una01"]

    answers = [
        {"id": "097a45aa", "src": "dev", "answerable": True, "status": "success", "error": None, "answer": "Wrong [S1]", "contexts": ["Irrelevant text."], "latency": 1.0, "retrieved": [{"parent_id": "p1", "pages": [1]}]},
        {"id": "clean001", "src": "dev", "answerable": True, "status": "success", "error": None, "answer": "Alpha beta gamma delta epsilon [S1].", "contexts": ["Alpha beta gamma delta epsilon is here."], "latency": 1.0, "retrieved": [{"parent_id": "p2", "pages": [10]}]},
        {"id": "d2_ans01", "src": "dev2", "answerable": True, "status": "success", "error": None, "answer": "Dev2 beta gamma delta epsilon [S1].", "contexts": ["Dev2 beta gamma delta epsilon is here."], "latency": 1.0, "retrieved": [{"parent_id": "p3", "pages": [20]}]},
        {"id": "d2_una01", "src": "dev2", "answerable": False, "status": "success", "error": None, "answer": "I couldn't find this in the textbook.", "contexts": ["Something else."], "latency": 1.0, "retrieved": []},
    ]
    (tmp_path / "answers.jsonl").write_text("\n".join(json.dumps(a) for a in answers) + "\n", encoding="utf-8")

    class FakeCrossEncoder:
        def __init__(self, *args, **kwargs):
            self.model = types.SimpleNamespace(config=types.SimpleNamespace(id2label={0: "contradiction", 1: "entailment", 2: "neutral"}))

        def predict(self, pairs, **kwargs):
            return np.array([[0.1, 0.85, 0.05] for _ in pairs])

    monkeypatch.setitem(sys.modules, "sentence_transformers", types.SimpleNamespace(CrossEncoder=FakeCrossEncoder))
    eval_rag.score(work_dir=str(tmp_path), strict_ids=True)

    res = json.loads((tmp_path / "results.json").read_text(encoding="utf-8"))
    assert res["sources"]["dev"]["n"] == 2
    assert res["sources"]["dev_non_deictic"]["n"] == 1
    assert res["src:dev_non_deictic"]["hit@1"]["mean"] == 1.0
    assert res["src:dev"]["hit@1"]["mean"] == 0.5
    assert res["src:dev2:unanswerable"]["unanswerable_refusal_rate"]["mean"] == 1.0


def test_score_skip_nli_and_dev2_fast(tmp_path):
    """Verify skip_nli=True skips CrossEncoder loading while scoring retrieval/judge metrics cleanly."""
    from pathlib import Path
    import eval_rag

    bench = [
        {"id": "a1", "src": "dev2", "q": "Ans Q1?", "ref": "Alpha", "gold_pages": [20], "type": "text", "answerable": True},
        {"id": "u1", "src": "dev2", "q": "Unans Q1?", "ref": None, "gold_pages": [], "type": "unanswerable", "answerable": False},
    ]
    (tmp_path / "testset.jsonl").write_text("\n".join(json.dumps(r) for r in bench) + "\n", encoding="utf-8")
    answers = [
        {"id": "a1", "src": "dev2", "answerable": True, "status": "success", "error": None, "answer": "Alpha [S1].", "contexts": ["Alpha context"], "latency": 1.0, "retrieved": [{"parent_id": "p1", "pages": [20]}]},
        {"id": "u1", "src": "dev2", "answerable": False, "status": "success", "error": None, "answer": "I couldn't find this in the textbook.", "contexts": [], "latency": 1.0, "retrieved": []},
    ]
    (tmp_path / "answers.jsonl").write_text("\n".join(json.dumps(a) for a in answers) + "\n", encoding="utf-8")
    (tmp_path / "judgments.jsonl").write_text(json.dumps({"id": "a1", "which": "rag", "score": 2, "reason": "exact"}) + "\n", encoding="utf-8")

    eval_rag.score(work_dir=str(tmp_path), strict_ids=True, skip_nli=True)
    res = json.loads((tmp_path / "results.json").read_text(encoding="utf-8"))
    assert res["nli_skipped"] is True
    assert res["nli_config"]["skipped"] is True
    assert res["overall"]["hit@1"]["mean"] == 1.0
    assert res["overall"]["correctness_judge"]["mean"] == 1.0
    assert res["overall"]["unanswerable_refusal_rate"]["mean"] == 1.0
    assert res["faithfulness_status_counts"]["skipped_nli"] == 1

    fast_path = Path("evaluation/testdata/dev_fast_ids.json")
    if fast_path.exists():
        meta = json.loads(fast_path.read_text(encoding="utf-8"))
        assert meta["total"] == 30 and meta["answerable_n"] == 20 and meta["unanswerable_n"] == 10
        assert len(set(meta["ids"])) == 30


def test_step7_pysbd_textbook_splitter_and_cleaners():
    """Verify pysbd textbook splitter, safe >| cleaning, header stripping, and multi-tag citations."""
    from src.rag.evaluation.answer_metrics import (
        clean_answer_for_nli,
        clean_premise_for_nli,
        extract_citations as am_extract_citations,
        split_textbook_sentences,
    )

    text = (
        "[S1] Chapter 9, Section 9.3 | parent_section\n"
        "> Blockquote note: see Fig. 4.2 and Eq. (5.6) in Tab. 3.1 and Ex. 2.4 (Sec. 9.3, pp. 12-14).\n"
        "The transition probability > 0 satisfies p(s'|s) and π(a|s) with discount 0 . 9 [S1, S2].\n"
        "The return is given by:\n\n"
        "G_t = R_{t+1} + gamma G_{t+1},\n"
        "where gamma is the discount factor (S3) | S4."
    )
    sents = split_textbook_sentences(text, min_words=4)
    assert len(sents) == 3, f"Unexpected split: {sents}"
    assert "Fig. 4.2" in sents[0] and "Eq. (5.6)" in sents[0] and "Tab. 3.1" in sents[0]
    assert not sents[0].startswith(">")
    assert "probability > 0" in sents[1]
    assert "p(s'|s)" in sents[1] and "π(a|s)" in sents[1]
    assert "0.9" in sents[1]
    assert "[S1" not in sents[1] and "Chapter 9, Section 9.3 | parent_section" not in sents[0]
    assert "given by: G t" in sents[2] and ", where gamma" in sents[2]
    assert "(S3)" not in sents[2] and "| S4" not in sents[2]

    prem = clean_premise_for_nli("> Quote\nLine one has p(s'|s) > 0.\n| col1 | col2 |\n|---|---|\n| a | b |\nLine two.")
    assert "\n" in prem
    assert "p(s'|s) > 0" in prem
    assert not prem.startswith(">")

    ans = clean_answer_for_nli("See _G_<sub>t</sub> with p(s'|s) > 0 [S1, S2].")
    assert "p(s'|s) > 0" in ans and "G t" in ans

    cits = am_extract_citations("First [S1, S2], second (S3), third | S4.")
    assert [c["source_label"] for c in cits] == ["S1", "S2", "S3", "S4"]


def test_step7_short_answer_algebraic_table_and_sent_windows(tmp_path, monkeypatch):
    """Verify _parse_single_number algebraic guard, ordered table cue, fallback NLI, and 2-sent windows."""
    import sys
    import types
    import numpy as np
    import eval_rag

    assert eval_rag._parse_single_number("1 −α") is None
    assert eval_rag._parse_single_number("1-α") is None
    assert eval_rag._parse_single_number("35 minutes") == 35

    q_ord = "What is the reward when moving from low to high?"
    q_toks = eval_rag._short_tokens(q_ord, drop_q_stop=True)
    row_right = eval_rag._score_table_row_match(["low -> high", "5"], ["transition", "reward"], q_toks, "5", 5, question=q_ord)
    row_wrong = eval_rag._score_table_row_match(["high -> low", "5"], ["transition", "reward"], q_toks, "5", 5, question=q_ord)
    assert row_right is not None and row_wrong is not None
    assert (row_right[0], row_right[1]) > (row_wrong[0], row_wrong[1])

    class MockNLI:
        def __init__(self, *args, **kwargs):
            self.model = types.SimpleNamespace(config=types.SimpleNamespace(label2id={"contradiction": 0, "entailment": 1, "neutral": 2}))

        def predict(self, pairs, **kwargs):
            out = []
            for prem, hyp in pairs:
                # Only 2-sentence window has both "Alpha" and "Beta"; short-answer fallback checks "1 −α"
                if ("Alpha" in prem and "Beta" in prem) or ("1 −α" in prem and "1 −α" in hyp):
                    out.append([0.05, 0.90, 0.05])
                else:
                    out.append([0.10, 0.10, 0.80])
            return np.array(out)

    # Fallback from table to contextualized_nli when algebraic answer misses symbolic cell match
    table_ctx = ["| state | formula |\n|---|---|\n| alpha | 1 −α |\n"]
    res_alg = eval_rag.evaluate_short_answer_faithfulness(
        "What is the formula for state alpha?",
        "1 −α",
        table_ctx,
        nli=MockNLI(),
        ent_idx=1,
    )
    assert res_alg["status"] == "evaluated" and res_alg["score"] == 1.0

    # score() uses 2-sentence windows + claims_clean + nli_prob_cache for faithfulness_nli_sent
    monkeypatch.setitem(sys.modules, "sentence_transformers", types.SimpleNamespace(CrossEncoder=MockNLI))
    (tmp_path / "testset.jsonl").write_text(
        json.dumps({"id": "q1", "src": "dev2", "q": "Explain Alpha and Beta.", "ref": "Alpha and Beta.", "gold_pages": [1], "type": "text", "answerable": True}) + "\n",
        encoding="utf-8",
    )
    (tmp_path / "answers.jsonl").write_text(
        json.dumps({
            "id": "q1", "src": "dev2", "answerable": True, "status": "success", "error": None,
            "answer": "Alpha and Beta work together in this method [S1].",
            "contexts": ["Alpha starts the process here. Beta finishes the process cleanly."],
            "latency": 0.5, "retrieved": [{"parent_id": "p1", "pages": [1]}],
        }) + "\n",
        encoding="utf-8",
    )
    (tmp_path / "judgments.jsonl").write_text(
        json.dumps({"id": "q1", "which": "rag", "score": 2, "reason": "exact"}) + "\n",
        encoding="utf-8",
    )
    eval_rag.score(work_dir=str(tmp_path), strict_ids=True, skip_nli=False)
    res = json.loads((tmp_path / "results.json").read_text(encoding="utf-8"))
    assert res["overall"]["faithfulness_nli_sent"]["mean"] == 1.0


def test_step7_nli_audit_and_label_cli_eval_dir(tmp_path, monkeypatch):
    """Verify scripts/nli_audit.py and scripts/label_cli.py support --eval-dir."""
    import sys
    from scripts import label_cli, nli_audit

    claims_file = tmp_path / "nli_claims.jsonl"
    claims_file.write_text(
        json.dumps({
            "claim_id": "q1-c01", "question_id": "q1", "question": "Q?",
            "sentence": "A valid test sentence.", "best_context_window": "Context.", "verdict": "supported",
        }) + "\n",
        encoding="utf-8",
    )
    monkeypatch.setattr(sys, "argv", ["nli_audit.py", "sample", "--eval-dir", str(tmp_path), "--n", "1"])
    nli_audit.main()
    assert (tmp_path / "nli_audit.csv").exists()
    assert (tmp_path / "nli_audit_key.json").exists()

    seen = {}
    monkeypatch.setattr(label_cli, "_run_interactive", lambda p, m: seen.update({"path": p, "mode": m}) or 0)
    monkeypatch.setattr(sys, "argv", ["label_cli.py", "nli", "--eval-dir", str(tmp_path)])
    assert label_cli.main() == 0
    assert seen["path"] == tmp_path / "nli_audit.csv"


def test_step7_review_regressions_math_tags_newlines_and_short_table(tmp_path, monkeypatch):
    """Regression tests for reviewer-b findings: < > math, newline decimals, n-1/x+1, math table match, and short_method."""
    import sys
    import types
    import numpy as np
    import eval_rag
    from src.rag.evaluation.answer_metrics import clean_answer_for_nli, split_textbook_sentences

    # 1. Math '< ... >' must NOT be stripped as HTML
    math_ineq = clean_answer_for_nli("If 0 < gamma < 1 and R > 0, the sum converges.")
    assert "0 < gamma < 1 and R > 0" in math_ineq

    # 2. Trailing number before newline must NOT merge with next line's list number
    nl_sents = split_textbook_sentences("See Section 4.\n2. Next item starts here.", min_words=2)
    assert any("Section 4." in s for s in nl_sents)
    assert not any("4.2" in s for s in nl_sents)

    # 3. Algebraic expressions 'n-1' and 'x + 1' rejected, while 'value is -3' works
    assert eval_rag._parse_single_number("n-1") is None
    assert eval_rag._parse_single_number("x + 1") is None
    assert eval_rag._parse_single_number("value is -3") == -3

    # 4. Normalized math cell matching in _score_table_row_match / structured_table
    tbl = ["| state | formula |\n|---|---|\n| alpha | 1−α |\n"]
    res_tbl = eval_rag.evaluate_short_answer_faithfulness(
        "What is the formula for alpha?",
        "1_−α_ [S2]",
        tbl,
    )
    assert res_tbl["status"] == "evaluated" and res_tbl["score"] == 1.0 and res_tbl["method"] == "structured_table"

    # 5. score() populates faithfulness_nli_sent_plus_short when clean_response_text reduces to <4 words
    class DummyNLI:
        def __init__(self, *args, **kwargs):
            self.model = types.SimpleNamespace(config=types.SimpleNamespace(label2id={"contradiction": 0, "entailment": 1, "neutral": 2}))

        def predict(self, pairs, **kwargs):
            return np.array([[0.05, 0.90, 0.05] for _ in pairs])

    monkeypatch.setitem(sys.modules, "sentence_transformers", types.SimpleNamespace(CrossEncoder=DummyNLI))
    (tmp_path / "testset.jsonl").write_text(
        json.dumps({"id": "q1", "src": "dev2", "q": "What is the method?", "ref": "Sarsa", "gold_pages": [1], "type": "text", "answerable": True}) + "\n",
        encoding="utf-8",
    )
    (tmp_path / "answers.jsonl").write_text(
        json.dumps({
            "id": "q1", "src": "dev2", "answerable": True, "status": "success", "error": None,
            "answer": "In [S1], it is Sarsa.",
            "contexts": ["Sarsa is an on-policy TD control algorithm."],
            "latency": 0.5, "retrieved": [{"parent_id": "p1", "pages": [1]}],
        }) + "\n",
        encoding="utf-8",
    )
    (tmp_path / "judgments.jsonl").write_text(
        json.dumps({"id": "q1", "which": "rag", "score": 2, "reason": "exact"}) + "\n",
        encoding="utf-8",
    )
    eval_rag.score(work_dir=str(tmp_path), strict_ids=True, skip_nli=False)
    res = json.loads((tmp_path / "results.json").read_text(encoding="utf-8"))
    assert res["overall"]["faithfulness_nli_sent_plus_short"]["mean"] == 1.0


if __name__ == "__main__":
    test_extract_citations()
    test_evaluate_chunk_legacy()
    test_hit_rate_vs_conventional_recall()
    test_multiple_relevant_chunks_with_denominator()
    test_zero_relevant_candidates()
    test_duplicate_parent_deduplication()
    test_fewer_than_k_returned_parents()
    test_multiple_evidence_locations_verified_vs_pending_rejected()
    test_backward_compatibility_legacy_schema()
    test_paired_bootstrap_resampling()
    print("All evaluation tests passed successfully!")
