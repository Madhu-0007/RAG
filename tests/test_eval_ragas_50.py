"""
tests/test_eval_ragas_50.py — Unit tests for the v2 50-question evaluation runner, NLI calibration, and blind audit.
"""

from __future__ import annotations

import csv
import json
import sys
from pathlib import Path
from unittest.mock import MagicMock, patch

import numpy as np
import pytest

PROJECT_ROOT = Path(__file__).resolve().parent.parent
if str(PROJECT_ROOT) not in sys.path:
    sys.path.insert(0, str(PROJECT_ROOT))

from eval_ragas_50 import (
    _best_lexical_window,
    _extract_ragas_row,
    _load_seed_records,
    _wilson_ci,
    analyze_nli_and_hallucination,
    clean_response_text,
    clear_stage_artifacts,
    compute_question_ir_metrics,
    generate_fr_markdown,
    load_questions,
    resolve_gold_parents,
    retrieve_uncapped_k,
    run_stage3_metrics,
    run_stage4_ragas,
)
from scripts.nli_audit import compute_nli_agreement, sample_nli_audit


def test_load_questions_reads_50_ragas_questions():
    questions = load_questions(str(PROJECT_ROOT / "evaluation" / "testdata" / "regression_50.jsonl"))
    assert len(questions) == 50
    assert len({q["id"] for q in questions}) == 50
    assert sum(1 for q in questions if q["answerable"]) == 45
    assert sum(1 for q in questions if not q["answerable"]) == 5


def test_load_seed_records_keeps_abstained_and_skips_errors(tmp_path):
    seed_file = tmp_path / "stage1_outputs.jsonl"
    rows = [
        {"id": "rg-01", "status": "success", "answer": "Valid answer [S1]", "contexts": ["Ctx"], "latency_ms": 1200.0},
        {"id": "rg-10", "status": "abstained", "answer": "I couldn't find this in the textbook.", "contexts": []},
        {"id": "rg-47", "status": "llm_error", "answer": "Fallback error", "contexts": ["Ctx"]},
    ]
    seed_file.write_text("\n".join(json.dumps(r) for r in rows) + "\n", encoding="utf-8")
    loaded = _load_seed_records(seed_path=str(seed_file), fallback_path=str(tmp_path / "missing.json"))
    assert set(loaded.keys()) == {"rg-01", "rg-10"}
    assert _load_seed_records(seed_path="", fallback_path=str(seed_file)) == {}


def test_retrieve_uncapped_k_ignores_2800_word_budget():
    parents = {
        f"p-{i}": {
            "parent_id": f"p-{i}",
            "chapter_no": 1,
            "min_page_no": i,
            "max_page_no": i,
            "word_count": 700,
            "text": "word " * 700,
        }
        for i in range(1, 11)
    }
    mock_hybrid = MagicMock()
    mock_hybrid.parents = parents
    mock_hybrid.cfg = {"CANDIDATE_POOL_SIZE": 40}
    mock_hybrid.reranker = None
    mock_hybrid.reranker_weight = 0.0
    mock_hybrid.reranker_include_tables = True
    mock_hybrid.rerank_top_parents = 10
    fused = [{"chunk_id": f"c-{i}", "parent_id": f"p-{i}", "chunk_type": "text", "score": 1.0 / i} for i in range(1, 11)]
    mock_hybrid._dense_candidates.return_value = fused
    mock_hybrid._bm25_candidates.return_value = []
    mock_hybrid._label_matches.return_value = []
    mock_hybrid._rrf_fuse.return_value = fused

    mock_ret = MagicMock()
    mock_ret._hybrid = mock_hybrid
    hits = retrieve_uncapped_k(mock_ret, "test query", k=10)
    assert len(hits) == 10


def test_resolve_gold_parents_and_ir_metrics():
    parents = [
        {"parent_id": "p-ch1-1", "chapter_no": 1, "section_title": "**1.1 RL**", "min_page_no": 3, "max_page_no": 4},
        {"parent_id": "p-ch1-2", "chapter_no": 1, "section_title": "**1.2 Examples**", "min_page_no": 4, "max_page_no": 6},
    ]
    q = {"expected_chapter": 1, "expected_chapters": [1], "expected_section": "1.1 RL", "gold_pages": [3]}
    gold = resolve_gold_parents(q, parents)
    assert gold == ["p-ch1-1"]

    retrieved = [
        {"parent_id": "other", "chapter_no": 2, "min_page_no": 20, "max_page_no": 22},
        {"parent_id": "p-ch1-1", "chapter_no": 1, "min_page_no": 3, "max_page_no": 4},
        {"parent_id": "p-ch1-1", "chapter_no": 1, "min_page_no": 3, "max_page_no": 4},
    ]
    ir = compute_question_ir_metrics(q, retrieved, gold, ks=[1, 4])
    assert ir["hit@1"] == 0.0
    assert ir["hit@4"] == 1.0
    assert ir["precision@1"] == 0.0
    assert ir["recall@4"] == pytest.approx(1.0)
    assert ir["mrr@4"] == pytest.approx(0.5)
    assert 0.5 < ir["ndcg@4"] < 1.0


def test_nli_softmax_entail_neutral_contra_best_overlap():
    # Softmax thresholds: max P(entail) >= 0.50 -> supported;
    # else highest-overlap window P(contra) >= 0.90 -> contradicted; else neutral.
    mock_nli = MagicMock()

    def fake_predict(pairs, batch_size=8, show_progress_bar=False):
        out = []
        for prem, hyp in pairs:
            h_low = hyp.lower()
            if "entailed claim" in h_low:
                out.append([0.0, 3.0, 0.0])  # softmax P(entail) ~ 0.91
            elif "contradicted claim" in h_low:
                if "matching topic" in prem.lower():
                    out.append([5.0, 0.0, 0.0])  # softmax P(contra) ~ 0.99 on highest-overlap window
                else:
                    out.append([0.0, 0.0, 3.0])  # neutral on unrelated windows
            else:
                if "unrelated contrast" in prem.lower():
                    # Unrelated window triggers contra, should NOT trigger contradiction when overlap is lower
                    out.append([5.0, 0.0, 0.0])
                else:
                    out.append([0.0, 0.0, 3.0])
        return np.array(out)

    mock_nli.predict.side_effect = fake_predict
    ans = (
        "This first entailed claim matches the textbook context [S1]. "
        "This second contradicted claim reverses matching topic facts [S1]. "
        "This third claim about topic alpha remains strictly neutral."
    )
    ctxs = [
        "Detailed textbook matching topic sentence reversing nothing on contradicted facts.",
        "Detailed textbook section covering topic alpha remains without stating details.",
        "Unrelated contrast sentence from another chapter.",
    ]
    res, claim_rows = analyze_nli_and_hallucination(
        "Sample?", ans, ctxs, mock_nli, ent_idx=1, contra_idx=0, nli_cache={}, qid="rg-01"
    )
    assert res["nli_entailed"] == pytest.approx(1 / 3, abs=1e-3)
    assert res["nli_contradicted"] == pytest.approx(1 / 3, abs=1e-3)
    assert res["nli_neutral"] == pytest.approx(1 / 3, abs=1e-3)
    assert res["nli_entailed"] + res["nli_neutral"] + res["nli_contradicted"] == pytest.approx(1.0, abs=1e-2)
    assert [c["verdict"] for c in claim_rows] == ["supported", "contradicted", "neutral"]


def test_clean_response_text_strips_citations_and_html():
    raw = "The step-size is _α_ = <u>1</u>/m. [S1, S2]"
    cleaned = clean_response_text(raw)
    assert "[S1" not in cleaned
    assert "<u>" not in cleaned


def test_generate_fr1_and_eval_report(tmp_path):
    wd = tmp_path / "work"
    wd.mkdir()
    report_path = tmp_path / "report.md"
    questions = [{"id": "rg-01", "answerable": True}, {"id": "rg-10", "answerable": False}]
    s3_rows = [
        {
            "id": "rg-01", "answerable": True, "eval_status": "evaluated", "latency_ms": 9500.0,
            "hit@1": 1.0, "hit@3": 1.0, "hit@4": 1.0, "hit@10": 1.0, "precision@1": 1.0,
            "page_recall@4": 1.0, "page_recall@10": 1.0, "parent_recall@4": 1.0, "parent_recall@10": 1.0,
            "mrr@4": 1.0, "mrr@10": 1.0, "ndcg@4": 1.0, "ndcg@10": 1.0,
            "nli_entailed": 0.90, "nli_neutral": 0.10, "nli_contradicted": 0.0,
            "correctness_judge": 1.0, "false_refusal_rate": 0.0,
        },
        {
            "id": "rg-10", "answerable": False, "eval_status": "abstained", "latency_ms": 25.0,
            "unanswerable_hallucination_rate": 0.0, "unanswerable_refusal_rate": 1.0,
        },
    ]
    (wd / "stage3_metrics.json").write_text(json.dumps(s3_rows), encoding="utf-8")
    (wd / "stage4_ragas_meta.json").write_text(json.dumps({"ragas_llm": "llama3.1:latest"}), encoding="utf-8")
    (wd / "stage4_ragas_progress.jsonl").write_text(
        json.dumps(
            {
                "id": "rg-01",
                "ragas_faithfulness": 0.95,
                "ragas_answer_relevancy": 0.90,
                "ragas_context_precision": 0.92,
                "ragas_context_recall": 1.0,
                "ragas_answer_correctness": 0.88,
                "ragas_mean": 0.93,
            }
        )
        + "\n",
        encoding="utf-8",
    )

    generate_fr_markdown(questions, work_dir=str(wd), report_path=str(report_path))
    text = report_path.read_text(encoding="utf-8")
    assert "- Hit@4 = 100.00% (n=1)" in text
    assert "- Faithfulness (NLI Entailed) = 90.00% (n=1)" in text
    assert "- Hallucination Detection (NLI Contradicted) = 0.00% (n=1)" in text
    assert "## RAGAS (`judge=llama3.1:latest`)" in text
    assert (wd / "EVAL_REPORT.md").exists()


def test_nli_audit_sample_and_agree(tmp_path):
    claims_p = tmp_path / "stage3_claims.jsonl"
    claims_p.write_text(
        "\n".join(
            [
                json.dumps({"claim_id": "rg-01-c01", "question_id": "rg-01", "question": "Q?", "sentence": "S1", "best_context_window": "W1", "verdict": "supported"}),
                json.dumps({"claim_id": "rg-02-c01", "question_id": "rg-02", "question": "Q2?", "sentence": "S2", "best_context_window": "W2", "verdict": "neutral"}),
            ]
        )
        + "\n",
        encoding="utf-8",
    )
    csv_p = tmp_path / "nli_audit.csv"
    key_p = tmp_path / "nli_audit_key.json"
    n = sample_nli_audit(str(claims_p), str(csv_p), str(key_p), n=25, seed=42)
    assert n == 2

    rows = list(csv.DictReader(open(csv_p, encoding="utf-8")))
    for r in rows:
        r["human"] = "supported" if r["claim_id"] == "rg-01-c01" else "neutral"
    with open(csv_p, "w", newline="", encoding="utf-8") as f:
        w = csv.DictWriter(f, fieldnames=list(rows[0].keys()))
        w.writeheader()
        w.writerows(rows)

    res = compute_nli_agreement(str(csv_p), str(key_p))
    assert res["accuracy"] == 1.0
    assert res["cohens_kappa"] == 1.0


def test_stage3_unanswerable_llm_error_not_counted_as_abstained(tmp_path):
    wd = tmp_path / "work"
    wd.mkdir()
    parents_path = tmp_path / "parents.json"
    parents_path.write_text("[]", encoding="utf-8")

    (wd / "stage1_outputs.jsonl").write_text(
        json.dumps(
            {
                "id": "rg-47",
                "q": "Unanswerable Q?",
                "answerable": False,
                "answer": "I couldn't find this in the textbook (LLM generation service unavailable).",
                "contexts": ["Some context"],
                "status": "llm_error",
                "latency_ms": 20000.0,
                "retrieved_k10": [],
            }
        )
        + "\n",
        encoding="utf-8",
    )

    mock_nli = MagicMock()
    mock_nli.model.config.id2label = {0: "contradiction", 1: "entailment", 2: "neutral"}
    with patch("sentence_transformers.CrossEncoder", return_value=mock_nli):
        out_path = run_stage3_metrics(
            [{"id": "rg-47", "q": "Unanswerable Q?", "answerable": False}],
            work_dir=str(wd),
            parents_path=str(parents_path),
        )

    rows = json.loads(Path(out_path).read_text(encoding="utf-8"))
    assert len(rows) == 1
    assert rows[0]["eval_status"] == "llm_error"
    assert "unanswerable_refusal_rate" not in rows[0]


def test_extract_ragas_row_and_clear_stage(tmp_path):
    r = _extract_ragas_row("rg-01", {"faithfulness": 0.9, "answer_relevancy": float("nan")})
    assert r["ragas_faithfulness"] == 0.9
    assert r["ragas_answer_relevancy"] is None
    assert r["ragas_mean"] == 0.9

    f = tmp_path / "stage1_outputs.jsonl"
    f.write_text("{}\n", encoding="utf-8")
    clear_stage_artifacts(str(tmp_path), "rag")
    assert not f.exists()


def test_clean_response_text_removes_dangling_leadins():
    raw = "According to [S1], a distribution model covers all possibilities, as shown in [S2]. Based on [S1, S3], TD(0) bootstraps ([S1])."
    cleaned = clean_response_text(raw)
    assert "According to," not in cleaned
    assert not cleaned.startswith(",")
    assert cleaned.startswith("A distribution model covers all possibilities.")
    assert "TD(0) bootstraps." in cleaned
    assert "[S" not in cleaned
    assert "()" not in cleaned


def test_best_lexical_window_prefers_high_f1_over_bloated_window():
    claim = "Convergence requires that all state action pairs continue to be updated."
    bloated = (
        "Chapter 5 discussion of independent policies and state values in stochastic settings "
        "shows convergence analysis simplifies proofs across pairs when exploring starts or "
        "random updates continue in unrelated backup diagrams with extra filler terms."
    )
    focused = "Correct convergence requires that all state-action pairs continue to be updated."
    assert _best_lexical_window(claim, [bloated, focused]) == focused


def test_wilson_ci_bounds_on_edge_proportions():
    ci_full = _wilson_ci(5, 5)
    assert ci_full is not None
    assert ci_full["mean"] == 1.0
    assert ci_full["ci_method"] == "wilson"
    assert 0.50 < ci_full["ci95"][0] < 0.70
    assert ci_full["ci95"][1] == 1.0

    ci_zero = _wilson_ci(0, 45)
    assert ci_zero is not None
    assert ci_zero["ci95"][0] == 0.0
    assert 0.05 < ci_zero["ci95"][1] < 0.12


def test_micro_nli_and_baseline_comparison_in_report(tmp_path):
    wd = tmp_path / "work"
    wd.mkdir()
    testset = tmp_path / "bench.jsonl"
    testset.write_text('{"id":"rg-01","q":"Q1"}\n{"id":"rg-02","q":"Q2"}\n', encoding="utf-8")
    base_sum = tmp_path / "base_summary.json"
    base_sum.write_text(json.dumps({"retrieval": {"hit@1": 0.5}, "generation": {"nli_entailed": 0.5}}), encoding="utf-8")

    s3_rows = [
        {
            "id": "rg-01", "answerable": True, "eval_status": "evaluated", "latency_ms": 1000.0,
            "hit@1": 1.0, "n_claims": 1, "nli_entailed_count": 1, "nli_neutral_count": 0, "nli_contradicted_count": 0,
            "nli_entailed": 1.0, "nli_neutral": 0.0, "nli_contradicted": 0.0, "correctness_judge": 1.0, "false_refusal_rate": 0.0,
        },
        {
            "id": "rg-02", "answerable": True, "eval_status": "evaluated", "latency_ms": 2000.0,
            "hit@1": 1.0, "n_claims": 3, "nli_entailed_count": 1, "nli_neutral_count": 2, "nli_contradicted_count": 0,
            "nli_entailed": 0.3333, "nli_neutral": 0.6667, "nli_contradicted": 0.0, "correctness_judge": 0.5, "false_refusal_rate": 0.0,
        },
    ]
    (wd / "stage3_metrics.json").write_text(json.dumps(s3_rows), encoding="utf-8")
    res_md = tmp_path / "RESULTS.md"
    summary = generate_fr_markdown(
        [{"id": "rg-01", "answerable": True}, {"id": "rg-02", "answerable": True}],
        work_dir=str(wd),
        report_path=str(tmp_path / "report.md"),
        testset_path=str(testset),
        baseline_summary_path=str(base_sum),
        results_md_path=str(res_md),
    )
    # Macro NLI = (1.0 + 0.3333)/2 = 0.6667; Micro NLI = (1 + 1) / (1 + 3) = 0.5
    assert summary["generation"]["nli_entailed"] == pytest.approx(0.6667, abs=1e-3)
    assert summary["generation"]["nli_micro_entailed"] == pytest.approx(0.5, abs=1e-4)
    assert summary["total_claims"] == 4
    assert len(summary["benchmark_sha256"]) == 64
    rep = res_md.read_text(encoding="utf-8")
    assert "Baseline vs. Current Comparison" in rep
    assert "Metric Definitions & Methodology" in rep


def test_stage4_archives_progress_when_judge_changes(tmp_path):
    wd = tmp_path / "work"
    wd.mkdir()
    (wd / "stage1_outputs.jsonl").write_text(
        json.dumps({"id": "rg-01", "status": "success", "answer": "Valid answer.", "contexts": ["Ctx"]}) + "\n",
        encoding="utf-8",
    )
    (wd / "stage4_ragas_meta.json").write_text(json.dumps({"ragas_llm": "gemma3:4b (self-judged)"}), encoding="utf-8")
    (wd / "stage4_ragas_progress.jsonl").write_text(json.dumps({"id": "rg-01", "ragas_mean": 0.5}) + "\n", encoding="utf-8")

    mock_cfg = {"LLM_MODEL": "gemma3:4b", "OLLAMA_HOST": "http://localhost:11434"}
    # Only test the reset + empty todo short-circuit when questions=[] after reset check; pass unanswerable Q so todo=[]
    with patch("src.rag.config.load_config", return_value=mock_cfg):
        run_stage4_ragas([{"id": "rg-10", "q": "Unans?", "answerable": False}], work_dir=str(wd), ragas_llm="llama3.1:latest")

    assert (wd / "stage4_ragas_progress.gemma3_4b_self-judged_.bak.jsonl").exists()
    assert not (wd / "stage4_ragas_progress.jsonl").exists()
    meta = json.loads((wd / "stage4_ragas_meta.json").read_text(encoding="utf-8"))
    assert meta["ragas_llm"] == "llama3.1:latest"
    assert meta["self_judged"] is False


def test_step7_ragas50_premise_cleaning_claims_and_nli_cache():
    """Verify _clean_premise_text, _split_clean_claims, and nli_cache forwarding on short answers."""
    import numpy as np
    from eval_ragas_50 import (
        _clean_premise_text,
        _split_clean_claims,
        analyze_nli_and_hallucination,
    )

    prem = _clean_premise_text("Line 1 has p(s'|s) > 0.\nLine 2 continues.")
    assert "p(s'|s) > 0" in prem
    assert "\n" in prem

    claims = _split_clean_claims("See Fig. 4.2 and Eq. (5.6) for the derivation. Policy iteration converges.", min_words=4)
    assert len(claims) == 1

    class MockNLI:
        def predict(self, pairs, **kwargs):
            return np.array([[0.05, 0.90, 0.05] for _ in pairs])

    nli_cache = {}
    metrics, _ = analyze_nli_and_hallucination(
        "What is the algorithm name?",
        "Sarsa",
        ["Sarsa is an on-policy TD control algorithm."],
        nli=MockNLI(),
        ent_idx=1,
        contra_idx=0,
        nli_cache=nli_cache,
        qid="q-short",
    )
    assert metrics["faithfulness_nli"] == 1.0
    assert len(nli_cache) > 0
