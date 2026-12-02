"""
tests/test_stats_and_ragas.py — Unit tests for vectorized paired bootstrap,
per-source dir comparator + exact McNemar + cluster NLI bootstrap, and Fast-30 RAGAS.

All tests run completely offline using mocks/fakes (no Ollama or HuggingFace network calls).
"""
from __future__ import annotations

import json
import types
from pathlib import Path

import pandas as pd
import pytest
from scipy.stats import binomtest

from scripts import compare_evals
from src.rag.evaluation import ragas_eval
from src.rag.evaluation.retrieval_metrics import (
    compare_eval_dirs,
    paired_bootstrap_retrieval,
    paired_bootstrap_test,
)


# ---------------------------------------------------------------------------
# 1. Vectorized paired_bootstrap_test & compatibility
# ---------------------------------------------------------------------------

def test_paired_bootstrap_vectorized_smoothed_p_and_edge_cases():
    # All positive differences -> count_opposite = 0, p_value must be > 0 due to (count+1)/(B+1)
    scores_a = [0.0] * 30
    scores_b = [1.0] * 30
    res = paired_bootstrap_test(scores_a, scores_b, n_resamples=2000, ci_level=0.95, random_seed=42)
    assert res["n_questions"] == 30
    assert res["n_resamples"] == 2000
    assert res["mean_baseline"] == 0.0
    assert res["mean_treatment"] == 1.0
    assert res["mean_difference"] == 1.0
    assert res["ci_lower"] == 1.0
    assert res["ci_upper"] == 1.0
    assert res["statistically_significant"] is True
    assert res["p_value"] > 0.0
    assert res["p_value"] == pytest.approx(round(2.0 / 2001.0, 4), abs=1e-6)

    # Determinism
    res2 = paired_bootstrap_test(scores_a, scores_b, n_resamples=2000, ci_level=0.95, random_seed=42)
    assert res == res2

    # Negative treatment
    res_neg = paired_bootstrap_test(scores_b, scores_a, n_resamples=2000, ci_level=0.95, random_seed=42)
    assert res_neg["mean_difference"] == -1.0
    assert res_neg["ci_upper"] == -1.0
    assert res_neg["statistically_significant"] is True
    assert res_neg["p_value"] > 0.0

    # Identical inputs -> obs_diff == 0 -> p_value == 1.0
    res_eq = paired_bootstrap_test([0.2, 0.8, 0.5], [0.2, 0.8, 0.5], n_resamples=500, random_seed=42)
    assert res_eq["mean_difference"] == 0.0
    assert res_eq["p_value"] == 1.0
    assert res_eq["statistically_significant"] is False


def test_paired_bootstrap_validation_and_retrieval_wrapper():
    with pytest.raises(ValueError, match="equal length"):
        paired_bootstrap_test([0.0, 1.0], [1.0])
    with pytest.raises(ValueError, match="empty"):
        paired_bootstrap_test([], [])
    with pytest.raises(ValueError, match="n_resamples"):
        paired_bootstrap_test([1.0], [1.0], n_resamples=0)
    with pytest.raises(ValueError, match="ci_level"):
        paired_bootstrap_test([1.0], [1.0], ci_level=1.5)

    base_qs = [{"retrieved": [{"relevance_label": "irrelevant"}]}] * 5
    trt_qs = [{"retrieved": [{"relevance_label": "highly_relevant"}]}] * 5
    wrapped = paired_bootstrap_retrieval(base_qs, trt_qs, metric="hit_rate", k=1, n_resamples=200)
    assert wrapped["metric"] == "hit_rate"
    assert wrapped["k"] == 1
    assert wrapped["mean_difference"] == 1.0
    assert wrapped["p_value"] > 0.0


# ---------------------------------------------------------------------------
# 2. compare_eval_dirs: alignment, McNemar, cluster-paired micro NLI, no pooling
# ---------------------------------------------------------------------------

def _write_pq(eval_dir: Path, rows: list[dict]) -> None:
    eval_dir.mkdir(parents=True, exist_ok=True)
    (eval_dir / "per_question.jsonl").write_text(
        "\n".join(json.dumps(r) for r in rows) + "\n",
        encoding="utf-8",
    )


def test_compare_eval_dirs_alignment_mcnemar_and_micro_nli(tmp_path):
    dir_a = tmp_path / "run_a"
    dir_b = tmp_path / "run_b"

    # Build dev2 (answerable + unanswerable) and dev (including 1 deictic ID + 1 clean ID)
    rows_a = [
        # dev2 answerable (4 items; q4 missing faithfulness_nli due to abstention in A)
        {
            "id": "d2_1", "src": "dev2", "type": "text", "answerable": True, "eval_status": "evaluated",
            "hit@1": 0.0, "hit@5": 1.0, "false_refusal_rate": 0.0, "has_contradiction": 1.0,
            "correctness_judge": 0.5, "faithfulness_nli": 0.5,
            "n_claims": 2, "nli_entailed_count": 1, "nli_neutral_count": 0, "nli_contradicted_count": 1,
        },
        {
            "id": "d2_2", "src": "dev2", "type": "text", "answerable": True, "eval_status": "evaluated",
            "hit@1": 0.0, "hit@5": 0.0, "false_refusal_rate": 0.0, "has_contradiction": 0.0,
            "correctness_judge": 0.0, "faithfulness_nli": 0.5,
            "n_claims": 4, "nli_entailed_count": 2, "nli_neutral_count": 2, "nli_contradicted_count": 0,
        },
        {
            "id": "d2_3", "src": "dev2", "type": "table", "answerable": True, "eval_status": "evaluated",
            "hit@1": 1.0, "hit@5": 1.0, "false_refusal_rate": 0.0, "has_contradiction": 0.0,
            "correctness_judge": 1.0, "faithfulness_nli": 1.0,
            "n_claims": 2, "nli_entailed_count": 2, "nli_neutral_count": 0, "nli_contradicted_count": 0,
        },
        {
            "id": "d2_4", "src": "dev2", "type": "text", "answerable": True, "eval_status": "abstained",
            "hit@1": 0.0, "hit@5": 0.0, "false_refusal_rate": 1.0,
            "correctness_judge": 0.0,
        },
        # dev2 extra item only in A
        {
            "id": "d2_only_a", "src": "dev2", "type": "text", "answerable": True, "eval_status": "evaluated",
            "hit@1": 1.0, "hit@5": 1.0, "false_refusal_rate": 0.0,
        },
        # dev2 unanswerable (2 items)
        {
            "id": "d2_u1", "src": "dev2", "type": "unanswerable", "answerable": False,
            "eval_status": "evaluated", "unanswerable_refusal_rate": 0.0,
        },
        {
            "id": "d2_u2", "src": "dev2", "type": "unanswerable", "answerable": False,
            "eval_status": "abstained", "unanswerable_refusal_rate": 1.0,
        },
        # dev (includes deictic ID 097a45aa and clean ID dev_c1)
        {
            "id": "097a45aa", "src": "dev", "type": "table", "answerable": True,
            "hit@1": 0.0, "hit@5": 0.0, "false_refusal_rate": 0.0,
        },
        {
            "id": "dev_c1", "src": "dev", "type": "text", "answerable": True,
            "hit@1": 1.0, "hit@5": 1.0, "false_refusal_rate": 0.0,
        },
    ]

    rows_b = [
        {
            "id": "d2_1", "src": "dev2", "type": "text", "answerable": True, "eval_status": "evaluated",
            "hit@1": 1.0, "hit@5": 1.0, "false_refusal_rate": 0.0, "has_contradiction": 0.0,
            "correctness_judge": 1.0, "faithfulness_nli": 1.0,
            "n_claims": 3, "nli_entailed_count": 3, "nli_neutral_count": 0, "nli_contradicted_count": 0,
        },
        {
            "id": "d2_2", "src": "dev2", "type": "text", "answerable": True, "eval_status": "evaluated",
            "hit@1": 1.0, "hit@5": 1.0, "false_refusal_rate": 0.0, "has_contradiction": 0.0,
            "correctness_judge": 1.0, "faithfulness_nli": 1.0,
            "n_claims": 1, "nli_entailed_count": 1, "nli_neutral_count": 0, "nli_contradicted_count": 0,
        },
        {
            "id": "d2_3", "src": "dev2", "type": "table", "answerable": True, "eval_status": "evaluated",
            "hit@1": 0.0, "hit@5": 1.0, "false_refusal_rate": 0.0, "has_contradiction": 0.0,
            "correctness_judge": 1.0, "faithfulness_nli": 1.0,
            "n_claims": 2, "nli_entailed_count": 2, "nli_neutral_count": 0, "nli_contradicted_count": 0,
        },
        {
            "id": "d2_4", "src": "dev2", "type": "text", "answerable": True, "eval_status": "evaluated",
            "hit@1": 1.0, "hit@5": 1.0, "false_refusal_rate": 0.0, "has_contradiction": 0.0,
            "correctness_judge": 1.0, "faithfulness_nli": 1.0,
            "n_claims": 2, "nli_entailed_count": 2, "nli_neutral_count": 0, "nli_contradicted_count": 0,
        },
        {
            "id": "d2_only_b", "src": "dev2", "type": "text", "answerable": True, "eval_status": "evaluated",
            "hit@1": 0.0, "hit@5": 0.0, "false_refusal_rate": 0.0,
        },
        {
            "id": "d2_u1", "src": "dev2", "type": "unanswerable", "answerable": False,
            "eval_status": "abstained", "unanswerable_refusal_rate": 1.0,
        },
        {
            "id": "d2_u2", "src": "dev2", "type": "unanswerable", "answerable": False,
            "eval_status": "abstained", "unanswerable_refusal_rate": 1.0,
        },
        {
            "id": "097a45aa", "src": "dev", "type": "table", "answerable": True,
            "hit@1": 1.0, "hit@5": 1.0, "false_refusal_rate": 0.0,
        },
        {
            "id": "dev_c1", "src": "dev", "type": "text", "answerable": True,
            "hit@1": 1.0, "hit@5": 1.0, "false_refusal_rate": 0.0,
        },
    ]

    _write_pq(dir_a, rows_a)
    _write_pq(dir_b, rows_b)

    report = compare_eval_dirs(dir_a, dir_b, B=500, seed=42)
    assert report["reporting_mode"] == "per_source_only"
    assert report["pooled_combined_omitted"] is True
    assert "overall" not in report["comparisons"]

    comps = report["comparisons"]
    assert {"dev2", "dev2:answerable", "dev2:unanswerable", "dev", "dev_non_deictic"} <= set(comps)

    # dev2:answerable alignment check
    d2_ans = comps["dev2:answerable"]
    assert d2_ans["n_a"] == 5
    assert d2_ans["n_b"] == 5
    assert d2_ans["n_paired"] == 4
    assert d2_ans["only_in_a"] == ["d2_only_a"]
    assert d2_ans["only_in_b"] == ["d2_only_b"]

    # Binary metric hit@1: pairs (0,1), (0,1), (1,0), (0,1) -> n01=3, n10=1
    hit1 = d2_ans["metrics"]["hit@1"]
    assert hit1["n_paired"] == 4
    assert hit1["mean_a"] == 0.25
    assert hit1["mean_b"] == 0.75
    assert hit1["delta"] == 0.5
    assert hit1["n01"] == 3
    assert hit1["n10"] == 1
    expected_p = float(binomtest(k=1, n=4, p=0.5, alternative="two-sided").pvalue)
    assert hit1["mcnemar_p"] == pytest.approx(expected_p, abs=1e-12)

    # Zero discordant pairs -> mcnemar_p == 1.0 (no ValueError from binomtest)
    dev_nd = comps["dev_non_deictic"]
    assert dev_nd["n_paired"] == 1
    assert dev_nd["metrics"]["hit@1"]["n01"] == 0
    assert dev_nd["metrics"]["hit@1"]["n10"] == 0
    assert dev_nd["metrics"]["hit@1"]["mcnemar_p"] == 1.0

    # Continuous/ordinal metric should NOT have McNemar keys
    corr = d2_ans["metrics"]["correctness_judge"]
    assert "mcnemar_p" not in corr
    assert corr["delta"] == pytest.approx(0.625, abs=1e-4)

    # Metric-level alignment when d2_4 lacked faithfulness_nli in A
    fnli = d2_ans["metrics"]["faithfulness_nli"]
    assert fnli["n_a"] == 3
    assert fnli["n_b"] == 4
    assert fnli["n_paired"] == 3
    assert fnli["only_in_b"] == ["d2_4"]

    # Cluster-paired micro NLI: paired IDs are d2_1, d2_2, d2_3 (d2_4 had 0 claims in A)
    # A claims: 2+4+2=8, entailed: 1+2+2=5 -> 5/8 = 0.625
    # B claims: 3+1+2=6, entailed: 3+1+2=6 -> 6/6 = 1.000
    micro = d2_ans["nli_micro"]
    assert micro["n_a"] == 3
    assert micro["n_b"] == 4
    assert micro["n_paired"] == 3
    assert micro["only_in_b"] == ["d2_4"]
    assert micro["claims_a"] == 8
    assert micro["claims_b"] == 6
    ent_micro = micro["entailed_rate"]
    assert ent_micro["mean_a"] == pytest.approx(0.625, abs=1e-4)
    assert ent_micro["mean_b"] == pytest.approx(1.0, abs=1e-4)
    assert ent_micro["delta"] == pytest.approx(0.375, abs=1e-4)
    assert ent_micro["p_value"] > 0.0

    # Unanswerable slice
    d2_unans = comps["dev2:unanswerable"]
    assert d2_unans["n_paired"] == 2
    ref_m = d2_unans["metrics"]["unanswerable_refusal_rate"]
    assert ref_m["n01"] == 1 and ref_m["n10"] == 0
    assert ref_m["delta"] == 0.5


def test_compare_eval_dirs_sets_filter_and_validation(tmp_path):
    dir_a = tmp_path / "a"
    dir_b = tmp_path / "b"
    _write_pq(dir_a, [
        {"id": "q1", "src": "dev", "answerable": True, "hit@1": 1.0},
        {"id": "q2", "src": "dev2", "answerable": True, "hit@1": 0.0},
    ])
    _write_pq(dir_b, [
        {"id": "q1", "src": "dev", "answerable": True, "hit@1": 1.0},
        {"id": "q2", "src": "dev2", "answerable": True, "hit@1": 1.0},
    ])

    filtered = compare_eval_dirs(dir_a, dir_b, sets=["dev2"], B=200, seed=42)
    assert filtered["sources_present"] == ["dev2"]
    assert "dev" not in filtered["comparisons"]
    assert "dev2:answerable" in filtered["comparisons"]

    with pytest.raises(FileNotFoundError):
        compare_eval_dirs(tmp_path / "missing", dir_b)

    # Duplicate (src, id) raises ValueError
    _write_pq(dir_a, [
        {"id": "dup1", "src": "dev2", "answerable": True, "hit@1": 1.0},
        {"id": "dup1", "src": "dev2", "answerable": True, "hit@1": 0.0},
    ])
    with pytest.raises(ValueError, match="Duplicate"):
        compare_eval_dirs(dir_a, dir_b)


def test_compare_evals_cli_json_and_text(tmp_path, capsys):
    dir_a = tmp_path / "a"
    dir_b = tmp_path / "b"
    out_json = tmp_path / "cmp.json"
    _write_pq(dir_a, [
        {"id": "q1", "src": "dev2", "answerable": True, "hit@1": 0.0, "n_claims": 2, "nli_entailed_count": 1, "nli_neutral_count": 1, "nli_contradicted_count": 0},
    ])
    _write_pq(dir_b, [
        {"id": "q1", "src": "dev2", "answerable": True, "hit@1": 1.0, "n_claims": 2, "nli_entailed_count": 2, "nli_neutral_count": 0, "nli_contradicted_count": 0},
    ])

    rc = compare_evals.main([str(dir_a), str(dir_b), "--sets", "dev2", "--B", "200", "--json", "--out", str(out_json)])
    assert rc == 0
    captured = capsys.readouterr()
    parsed = json.loads(captured.out)
    assert parsed["sources_present"] == ["dev2"]
    assert out_json.exists()

    rc_txt = compare_evals.main([str(dir_a), str(dir_b), "--B", "200"])
    assert rc_txt == 0
    txt_out = capsys.readouterr().out
    assert "dev2:answerable" in txt_out
    assert "hit@1" in txt_out
    assert "mcnemar_p" in txt_out

    rc_err = compare_evals.main([str(tmp_path / "nope"), str(dir_b)])
    assert rc_err == 1


# ---------------------------------------------------------------------------
# 3. ragas_eval.py defaults, cleaning, NaN handling, & Fast-30 mode
# ---------------------------------------------------------------------------

def test_ragas_evaluator_builders_and_bare_save_path(tmp_path, monkeypatch):
    captured_chat = {}
    captured_emb = {}

    class FakeChatOllama:
        def __init__(self, **kwargs):
            captured_chat.update(kwargs)
            self.model = kwargs.get("model")

    class FakeHFEmb:
        def __init__(self, **kwargs):
            captured_emb.update(kwargs)
            self.model_name = kwargs.get("model_name")

    monkeypatch.setattr(ragas_eval, "ChatOllama", FakeChatOllama)
    monkeypatch.setattr(ragas_eval, "HuggingFaceEmbeddings", FakeHFEmb)
    monkeypatch.setattr(ragas_eval, "LangchainLLMWrapper", lambda x: types.SimpleNamespace(langchain_llm=x))
    monkeypatch.setattr(ragas_eval, "LangchainEmbeddingsWrapper", lambda x: types.SimpleNamespace(embeddings=x))

    llm_wrap = ragas_eval.build_evaluator_llm()
    assert captured_chat["model"] == "llama3.1:latest"
    assert captured_chat["temperature"] == 0.0
    assert captured_chat["seed"] == 42
    assert captured_chat["num_ctx"] == 8192
    assert captured_chat["format"] == "json"
    assert ragas_eval._extract_llm_model_name(llm_wrap) == "llama3.1:latest"

    emb_wrap = ragas_eval.build_evaluator_embeddings()
    assert captured_emb["model_name"] == "BAAI/bge-small-en-v1.5"
    assert captured_emb["encode_kwargs"]["normalize_embeddings"] is True
    assert ragas_eval._extract_embedding_model_name(emb_wrap) == "BAAI/bge-small-en-v1.5"

    # Bare filename save_path in prepare_ragas_records must not fail on os.makedirs("")
    bench = tmp_path / "bench.json"
    parents = tmp_path / "parents.json"
    bench.write_text(json.dumps([{"question_id": "Q1", "question": "Q?", "expected_answer": "A", "gold_evidence": {}}]), encoding="utf-8")
    parents.write_text("[]", encoding="utf-8")
    monkeypatch.chdir(tmp_path)
    recs = ragas_eval.prepare_ragas_records(
        benchmark_path=str(bench),
        parents_path=str(parents),
        pipeline=None,
        save_path="bare_records.json",
    )
    assert len(recs) == 1
    assert (tmp_path / "bare_records.json").exists()


def test_evaluate_ragas_dataset_drops_ref_ctx_handles_none_nan_and_dynamic_models(tmp_path, monkeypatch):
    seen_datasets = []
    seen_run_configs = []

    def fake_evaluate(dataset, metrics, llm, embeddings, run_config):
        seen_datasets.append(dataset)
        seen_run_configs.append(run_config)
        df = pd.DataFrame([
            {
                "user_input": dataset[0]["user_input"],
                "response": dataset[0]["response"],
                "faithfulness": 0.9,
                "answer_relevancy": 0.85,
                "context_precision": 0.8,
                "context_recall": 1.0,
                "answer_correctness": 0.75,
            },
            {
                "user_input": dataset[1]["user_input"],
                "response": dataset[1]["response"],
                "faithfulness": None,
                "answer_relevancy": float("nan"),
                "context_precision": 0.5,
                "context_recall": 0.5,
                "answer_correctness": 0.5,
            },
        ])
        return types.SimpleNamespace(to_pandas=lambda: df)

    monkeypatch.setattr(ragas_eval, "evaluate", fake_evaluate)

    fake_llm = types.SimpleNamespace(langchain_llm=types.SimpleNamespace(model="custom-judge:8b"))
    fake_emb = types.SimpleNamespace(embeddings=types.SimpleNamespace(model_name="custom/emb-v2"))

    records = [
        {
            "question_id": "q1",
            "user_input": "What is TD?",
            "response": "According to [S1], TD learns from <u>experience</u> [S2].",
            "retrieved_contexts": ["Temporal difference learning updates estimates."],
            "reference": "TD learns directly from raw experience.",
            "reference_contexts": ["unused"],
        },
        {
            "question_id": "q2",
            "user_input": "What is MC?",
            "response": "MC uses complete returns [S1].",
            "retrieved_contexts": ["Monte Carlo waits until episode end."],
            "reference": "MC averages complete returns.",
            "reference_contexts": ["unused"],
        },
    ]

    summary = ragas_eval.evaluate_ragas_dataset(
        records,
        llm=fake_llm,
        embeddings=fake_emb,
        output_dir=str(tmp_path / "out"),
        unload_models=False,
    )

    assert "reference_contexts" not in seen_datasets[0].column_names
    assert "[S1]" not in seen_datasets[0][0]["response"]
    assert "<u>" not in seen_datasets[0][0]["response"]
    assert seen_run_configs[0].timeout == 240
    assert seen_run_configs[0].max_retries == 2
    assert seen_run_configs[0].max_wait == 30
    assert seen_run_configs[0].max_workers == 1

    assert summary["model_llm"] == "custom-judge:8b"
    assert summary["model_embeddings"] == "custom/emb-v2"
    assert summary["evaluated_successfully"] == 1
    assert summary["failed_evaluation_count"] == 1
    assert summary["per_question"][1]["faithfulness"] is None
    assert summary["per_question"][1]["answer_relevancy"] is None
    assert summary["metrics_summary"]["faithfulness"] == 0.9
    assert summary["metrics_bootstrap"]["context_precision"]["ci_method"] == "bootstrap"
    assert summary["metrics_bootstrap"]["context_precision"]["n"] == 2


def _make_mock_eval_dir(eval_dir: Path) -> None:
    eval_dir.mkdir(parents=True, exist_ok=True)
    testset = [
        # dev (1 deictic excluded + 4 valid across types)
        {"id": "097a45aa", "src": "dev", "type": "table", "q": "Deictic?", "ref": "Alpha", "answerable": True},
        {"id": "dev_t1", "src": "dev", "type": "text", "q": "Dev text 1?", "ref": "Ref dev1", "answerable": True},
        {"id": "dev_t2", "src": "dev", "type": "text", "q": "Dev text 2?", "ref": "Ref dev2", "answerable": True},
        {"id": "dev_i1", "src": "dev", "type": "image", "q": "Dev img 1?", "ref": "Ref dev3", "answerable": True},
        {"id": "dev_x1", "src": "dev", "type": "crossref", "q": "Dev xref 1?", "ref": "Ref dev4", "answerable": True},
        # dev2 (4 valid answerables, 1 abstained, 1 llm_error, 1 unanswerable)
        {"id": "d2_t1", "src": "dev2", "type": "text", "q": "D2 text 1?", "ref": "Ref d2 1", "answerable": True},
        {"id": "d2_t2", "src": "dev2", "type": "text", "q": "D2 text 2?", "ref": "Ref d2 2", "answerable": True},
        {"id": "d2_i1", "src": "dev2", "type": "image", "q": "D2 img 1?", "ref": "Ref d2 3", "answerable": True},
        {"id": "d2_tb1", "src": "dev2", "type": "table", "q": "D2 tbl 1?", "ref": "Ref d2 4", "answerable": True},
        {"id": "d2_abs", "src": "dev2", "type": "text", "q": "D2 abstained?", "ref": "Ref abs", "answerable": True},
        {"id": "d2_err", "src": "dev2", "type": "text", "q": "D2 error?", "ref": "Ref err", "answerable": True},
        {"id": "d2_una", "src": "dev2", "type": "unanswerable", "q": "D2 unans?", "ref": None, "answerable": False},
    ]
    answers = [
        {"id": "097a45aa", "src": "dev", "answerable": True, "status": "success", "answer": "Deictic ans [S1].", "contexts": ["Ctx"]},
        {"id": "dev_t1", "src": "dev", "answerable": True, "status": "success", "answer": "According to [S1], dev text one.", "contexts": ["Ctx dev1"]},
        {"id": "dev_t2", "src": "dev", "answerable": True, "status": "success", "answer": "Dev text two [S1].", "contexts": ["Ctx dev2"]},
        {"id": "dev_i1", "src": "dev", "answerable": True, "status": "success", "answer": "Dev img <u>one</u> [S2].", "contexts": ["Ctx dev3"]},
        {"id": "dev_x1", "src": "dev", "answerable": True, "status": "success", "answer": "Dev xref one [S1, S2].", "contexts": ["Ctx dev4"]},
        {"id": "d2_t1", "src": "dev2", "answerable": True, "status": "success", "answer": "D2 text one [S1].", "contexts": ["Ctx d2 1"]},
        {"id": "d2_t2", "src": "dev2", "answerable": True, "status": "success", "answer": "D2 text two [S1].", "contexts": ["Ctx d2 2"]},
        {"id": "d2_i1", "src": "dev2", "answerable": True, "status": "success", "answer": "D2 img one [S1].", "contexts": ["Ctx d2 3"]},
        {"id": "d2_tb1", "src": "dev2", "answerable": True, "status": "success", "answer": "D2 tbl one [S1].", "contexts": ["Ctx d2 4"]},
        {"id": "d2_abs", "src": "dev2", "answerable": True, "status": "abstained", "answer": "I couldn't find this.", "contexts": ["Ctx"]},
        {"id": "d2_err", "src": "dev2", "answerable": True, "status": "llm_error", "answer": "", "contexts": []},
        {"id": "d2_una", "src": "dev2", "answerable": False, "status": "success", "answer": "I couldn't find this.", "contexts": ["Ctx"]},
    ]
    (eval_dir / "testset.jsonl").write_text("\n".join(json.dumps(r) for r in testset) + "\n", encoding="utf-8")
    (eval_dir / "answers.jsonl").write_text("\n".join(json.dumps(r) for r in answers) + "\n", encoding="utf-8")


def test_fast_ragas_selection_excludes_ineligible_and_stratifies(tmp_path):
    eval_dir = tmp_path / "eval"
    _make_mock_eval_dir(eval_dir)

    sel = ragas_eval.select_fast_ragas_items(eval_dir, n=6, seed=42)
    assert sel["n_selected"] == 6
    assert sel["per_source_counts"] == {"dev": 3, "dev2": 3}
    ids = set(sel["ids"])
    assert "097a45aa" not in ids
    assert "d2_abs" not in ids
    assert "d2_err" not in ids
    assert "d2_una" not in ids

    # Response text is cleaned
    for item in sel["items"]:
        assert "[S1]" not in item["response"]
        assert "<u>" not in item["response"]

    # Deterministic repeat
    sel2 = ragas_eval.select_fast_ragas_items(eval_dir, n=6, seed=42)
    assert sel2["ids"] == sel["ids"]


def test_run_fast_ragas_eval_batch_fallback_checkpoint_resume_and_unloads(tmp_path, monkeypatch):
    eval_dir = tmp_path / "eval"
    out_dir = tmp_path / "ragas_out"
    _make_mock_eval_dir(eval_dir)

    unloaded_calls = []
    monkeypatch.setattr(
        ragas_eval,
        "unload_ollama_model",
        lambda model, host=ragas_eval.DEFAULT_OLLAMA_HOST, timeout=5.0: unloaded_calls.append(model) or True,
    )

    batch_sizes_seen = []
    call_count = {"n": 0}

    def flaky_evaluate(dataset, metrics, llm, embeddings, run_config):
        call_count["n"] += 1
        batch_sizes_seen.append(len(dataset))
        assert "reference_contexts" not in dataset.column_names
        assert run_config.max_workers == 1
        assert run_config.timeout == 240
        # Fail batch containing D2 img 1? to force per-item fallback; fail D2 img 1? individually too
        if len(dataset) > 1 and any("D2 img 1?" in r["user_input"] for r in dataset):
            raise RuntimeError("Simulated batch timeout")
        if len(dataset) == 1 and "D2 img 1?" in dataset[0]["user_input"]:
            raise ValueError("Simulated single-item JSON parse failure")
        rows = []
        for row in dataset:
            rows.append({
                "user_input": row["user_input"],
                "response": row["response"],
                "faithfulness": 0.9,
                "answer_relevancy": 0.8,
                "context_precision": 0.85,
                "context_recall": 0.95,
                "answer_correctness": 0.88,
            })
        return types.SimpleNamespace(to_pandas=lambda: pd.DataFrame(rows))

    monkeypatch.setattr(ragas_eval, "evaluate", flaky_evaluate)

    fake_llm = types.SimpleNamespace(langchain_llm=types.SimpleNamespace(model="llama3.1:latest"))
    fake_emb = types.SimpleNamespace(embeddings=types.SimpleNamespace(model_name="BAAI/bge-small-en-v1.5"))

    summary = ragas_eval.run_fast_ragas_eval(
        eval_dir=eval_dir,
        n=6,
        seed=42,
        out_dir=out_dir,
        llm=fake_llm,
        embeddings=fake_emb,
        batch_size=3,
        bootstrap_resamples=200,
    )

    # Unloaded gemma3:4b before & llama3.1:latest in finally
    assert unloaded_calls[0] == "gemma3:4b"
    assert unloaded_calls[-1] == "llama3.1:latest"

    # Batch size 3 -> fell back to 1,1,1 -> then second batch of 3
    assert batch_sizes_seen[0] == 3
    assert 1 in batch_sizes_seen

    assert (out_dir / "ragas_fast30_ids.json").exists()
    assert (out_dir / "ragas_progress.jsonl").exists()
    assert (out_dir / "ragas_meta.json").exists()
    assert (out_dir / "ragas_evaluation_results_latest.json").exists()

    assert summary["reporting_mode"] == "per_source_only"
    assert summary["pooled_combined_omitted"] is True
    assert summary["total_questions"] == 6
    assert summary["evaluated_successfully"] == 5
    assert summary["failed_evaluation_count"] == 1
    assert summary["sources"]["dev"]["metrics_summary"]["faithfulness"]["ci_method"] == "bootstrap"

    # Resume: only the 1 failed item (d2_i1) should be retried; 5 checkpointed items skipped
    retried_questions = []

    def resume_evaluate(dataset, metrics, llm, embeddings, run_config):
        for row in dataset:
            retried_questions.append(row["user_input"])
        return types.SimpleNamespace(
            to_pandas=lambda: pd.DataFrame([{
                "user_input": dataset[0]["user_input"],
                "response": dataset[0]["response"],
                "faithfulness": 0.7,
                "answer_relevancy": 0.7,
                "context_precision": 0.7,
                "context_recall": 0.7,
                "answer_correctness": 0.7,
            }])
        )

    monkeypatch.setattr(ragas_eval, "evaluate", resume_evaluate)
    resumed = ragas_eval.run_fast_ragas_eval(
        eval_dir=eval_dir,
        n=6,
        seed=42,
        out_dir=out_dir,
        llm=fake_llm,
        embeddings=fake_emb,
        batch_size=3,
        bootstrap_resamples=200,
    )
    assert retried_questions == ["D2 img 1?"]
    assert resumed["evaluated_successfully"] == 6
    assert resumed["failed_evaluation_count"] == 0

    # Changing judge archives stale ragas_progress.jsonl cleanly
    other_llm = types.SimpleNamespace(langchain_llm=types.SimpleNamespace(model="qwen2.5:14b"))
    monkeypatch.setattr(ragas_eval, "evaluate", resume_evaluate)

    def multi_evaluate(dataset, metrics, llm, embeddings, run_config):
        return types.SimpleNamespace(
            to_pandas=lambda: pd.DataFrame([
                {
                    "user_input": r["user_input"],
                    "response": r["response"],
                    "faithfulness": 0.6,
                    "answer_relevancy": 0.6,
                    "context_precision": 0.6,
                    "context_recall": 0.6,
                    "answer_correctness": 0.6,
                }
                for r in dataset
            ])
        )

    monkeypatch.setattr(ragas_eval, "evaluate", multi_evaluate)
    switched = ragas_eval.run_fast_ragas_eval(
        eval_dir=eval_dir,
        n=6,
        seed=42,
        out_dir=out_dir,
        llm=other_llm,
        embeddings=fake_emb,
        batch_size=3,
        bootstrap_resamples=200,
    )
    assert switched["model_llm"] == "qwen2.5:14b"
    assert (out_dir / "ragas_progress.llama3.1_latest.bak.jsonl").exists()


def test_run_fast_ragas_eval_unloads_judge_even_when_evaluate_crashes_and_cli(tmp_path, monkeypatch, capsys):
    eval_dir = tmp_path / "eval"
    out_dir = tmp_path / "out"
    _make_mock_eval_dir(eval_dir)

    unloaded = []
    monkeypatch.setattr(
        ragas_eval,
        "unload_ollama_model",
        lambda model, host=ragas_eval.DEFAULT_OLLAMA_HOST, timeout=5.0: unloaded.append(model) or True,
    )
    monkeypatch.setattr(
        ragas_eval,
        "build_evaluator_llm",
        lambda **kwargs: types.SimpleNamespace(langchain_llm=types.SimpleNamespace(model=kwargs.get("model", "llama3.1:latest"))),
    )
    monkeypatch.setattr(
        ragas_eval,
        "build_evaluator_embeddings",
        lambda **kwargs: types.SimpleNamespace(embeddings=types.SimpleNamespace(model_name=kwargs.get("model_name", "BAAI/bge-small-en-v1.5"))),
    )

    def exploding_evaluate(*args, **kwargs):
        raise KeyboardInterrupt("aborted")

    monkeypatch.setattr(ragas_eval, "evaluate", exploding_evaluate)
    with pytest.raises(KeyboardInterrupt):
        ragas_eval.run_fast_ragas_eval(eval_dir=eval_dir, n=3, seed=42, out_dir=out_dir)

    assert unloaded == ["gemma3:4b", "llama3.1:latest"]

    # CLI run with normal mocked evaluate
    unloaded.clear()
    monkeypatch.setattr(
        ragas_eval,
        "evaluate",
        lambda dataset, metrics, llm, embeddings, run_config: types.SimpleNamespace(
            to_pandas=lambda: pd.DataFrame([
                {
                    "user_input": r["user_input"],
                    "response": r["response"],
                    "faithfulness": 1.0,
                    "answer_relevancy": 1.0,
                    "context_precision": 1.0,
                    "context_recall": 1.0,
                    "answer_correctness": 1.0,
                }
                for r in dataset
            ])
        ),
    )
    rc = ragas_eval.main(["--eval-dir", str(eval_dir), "--n", "3", "--seed", "42", "--out", str(tmp_path / "cli_out"), "--sets", "dev2"])
    assert rc == 0
    out_txt = capsys.readouterr().out
    assert "Fast RAGAS done:" in out_txt
    assert "judge=llama3.1:latest" in out_txt
    assert unloaded == ["gemma3:4b", "llama3.1:latest"]
